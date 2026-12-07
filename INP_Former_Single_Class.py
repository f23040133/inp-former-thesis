import torch
import torch.nn as nn
import numpy as np
import os
import csv
import math
import random
from functools import partial
import warnings
from tqdm import tqdm
from torch.nn.init import trunc_normal_
import argparse
from optimizers import StableAdamW
from utils import evaluation_batch, WarmCosineScheduler, global_cosine_hm_adaptive, setup_seed, get_logger

# Dataset-Related Modules
from dataset import MVTecDataset, RealIADDataset
from dataset import get_data_transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

# Model-Related Modules
from models import vit_encoder
from models.uad import INP_Former
from models.vision_transformer import Mlp, Aggregation_Block, Prototype_Block


warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Helpers for ablations, AMP, checkpoint resuming and CSV logging.
# With default CLI values the training behaviour is identical to the original.
# ---------------------------------------------------------------------------
TRAIN_LOG_FIELDS = ['epoch', 'train_loss', 'i_auroc', 'i_ap', 'f1_max', 'p_auroc', 'p_ap', 'aupro']
METRIC_NAMES = ['I-AUROC', 'I-AP', 'I-F1_max', 'P-AUROC', 'P-AP', 'P-F1_max', 'AUPRO']


def global_cosine(a, b):
    # Plain cosine reconstruction loss (same as global_cosine_hm_adaptive without gradient scaling)
    cos_loss = torch.nn.CosineSimilarity()
    loss = 0
    for item in range(len(a)):
        a_ = a[item].detach()
        b_ = b[item]
        loss += torch.mean(1 - cos_loss(a_.reshape(a_.shape[0], -1), b_.reshape(b_.shape[0], -1)))
    return loss / len(a)


def reconstruction_loss(en, de, y):
    if y == 0:
        return global_cosine(en, de)
    # Pass integer exponents as int so the default (y=3) matches the original call exactly
    y = int(y) if float(y).is_integer() else y
    return global_cosine_hm_adaptive(en, de, y=y)


def load_checkpoint(path):
    # The scheduler state contains numpy arrays, so weights_only must be disabled on newer torch
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:  # torch < 1.13 has no weights_only argument
        return torch.load(path, map_location='cpu')


def get_rng_state():
    state = {'torch': torch.get_rng_state(), 'numpy': np.random.get_state(), 'random': random.getstate()}
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    torch.set_rng_state(state['torch'])
    np.random.set_state(state['numpy'])
    random.setstate(state['random'])
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def init_train_log(log_path, resume_epoch):
    # Fresh run: new file. Resumed run: keep only rows up to the checkpoint epoch.
    rows = []
    if resume_epoch > 0 and os.path.exists(log_path):
        with open(log_path, newline='') as f:
            rows = [r for r in csv.DictReader(f) if r.get('epoch') and int(r['epoch']) <= resume_epoch]
    with open(log_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=TRAIN_LOG_FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def append_train_log(log_path, epoch, train_loss, metrics=None):
    row = {'epoch': epoch, 'train_loss': '{:.6f}'.format(train_loss)}
    if metrics is not None:
        i_auroc, i_ap, i_f1, p_auroc, p_ap, _, aupro = metrics
        row.update({'i_auroc': '{:.6f}'.format(i_auroc), 'i_ap': '{:.6f}'.format(i_ap),
                    'f1_max': '{:.6f}'.format(i_f1), 'p_auroc': '{:.6f}'.format(p_auroc),
                    'p_ap': '{:.6f}'.format(p_ap), 'aupro': '{:.6f}'.format(aupro)})
    with open(log_path, 'a', newline='') as f:
        csv.DictWriter(f, fieldnames=TRAIN_LOG_FIELDS).writerow(row)


def write_per_category_csv(path, items, results):
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['category'] + METRIC_NAMES)
        for item, res in zip(items, results):
            writer.writerow([item] + ['{:.6f}'.format(v) for v in res])
        mean = np.mean(np.array(results, dtype=float), axis=0)
        writer.writerow(['mean'] + ['{:.6f}'.format(v) for v in mean])


def main(args):
    # Fixing the Random Seed
    setup_seed(args.seed)
    # Data Preparation
    data_transform, gt_transform = get_data_transforms(args.input_size, args.crop_size)

    if args.dataset == 'MVTec-AD' or args.dataset == 'VisA':
        train_path = os.path.join(args.data_path, args.item, 'train')
        test_path = os.path.join(args.data_path, args.item)

        train_data = ImageFolder(root=train_path, transform=data_transform)
        test_data = MVTecDataset(root=test_path, transform=data_transform, gt_transform=gt_transform, phase="test")
        train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=4,
                                                       drop_last=True)
        test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=4)
    elif args.dataset == 'Real-IAD' :
        train_data = RealIADDataset(root=args.data_path, category=args.item, transform=data_transform, gt_transform=gt_transform,
                                    phase='train')
        test_data = RealIADDataset(root=args.data_path, category=args.item, transform=data_transform, gt_transform=gt_transform,
                                   phase="test")
        train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=4,
                                                       drop_last=True)
        test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # Adopting a grouping-based reconstruction strategy similar to Dinomaly
    target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    fuse_layer_decoder = [[0, 1, 2, 3], [4, 5, 6, 7]]

    # Encoder info
    encoder = vit_encoder.load(args.encoder)
    if 'small' in args.encoder:
        embed_dim, num_heads = 384, 6
    elif 'base' in args.encoder:
        embed_dim, num_heads = 768, 12
    elif 'large' in args.encoder:
        embed_dim, num_heads = 1024, 16
        target_layers = [4, 6, 8, 10, 12, 14, 16, 18]
    else:
        raise "Architecture not in small, base, large."

    # Model Preparation
    Bottleneck = []
    INP_Guided_Decoder = []
    INP_Extractor = []

    # bottleneck
    Bottleneck.append(Mlp(embed_dim, embed_dim * 4, embed_dim, drop=0.))
    Bottleneck = nn.ModuleList(Bottleneck)

    # INP
    INP = nn.ParameterList(
                    [nn.Parameter(torch.randn(args.INP_num, embed_dim))
                     for _ in range(1)])

    # INP Extractor
    for i in range(1):
        blk = Aggregation_Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.,
                                qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8))
        INP_Extractor.append(blk)
    INP_Extractor = nn.ModuleList(INP_Extractor)

    # INP_Guided_Decoder
    for i in range(8):
        blk = Prototype_Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.,
                              qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8))
        INP_Guided_Decoder.append(blk)
    INP_Guided_Decoder = nn.ModuleList(INP_Guided_Decoder)

    model = INP_Former(encoder=encoder, bottleneck=Bottleneck, aggregation=INP_Extractor, decoder=INP_Guided_Decoder,
                             target_layers=target_layers,  remove_class_token=True, fuse_layer_encoder=fuse_layer_encoder,
                             fuse_layer_decoder=fuse_layer_decoder, prototype_token=INP)
    model = model.to(device)

    if args.phase == 'train':
        # Model Initialization
        trainable = nn.ModuleList([Bottleneck, INP_Guided_Decoder, INP_Extractor, INP])
        for m in trainable.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
        # define optimizer
        optimizer = StableAdamW([{'params': trainable.parameters()}],
                                lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=True, eps=1e-10)
        lr_scheduler = WarmCosineScheduler(optimizer, base_value=1e-3, final_value=1e-4, total_iters=args.total_epochs*len(train_dataloader),
                                           warmup_iters=100)
        # AMP (both are no-ops when --amp is not set)
        scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
        print_fn('train image number:{}'.format(len(train_data)))

        # Checkpoint / logging paths (one run directory per category)
        run_dir = os.path.join(args.save_dir, args.save_name, args.item)
        os.makedirs(run_dir, exist_ok=True)
        latest_path = os.path.join(run_dir, 'latest.pth')
        best_path = os.path.join(run_dir, 'best.pth')
        train_log_path = os.path.join(run_dir, 'training_log.csv')

        start_epoch = 0
        best_score = -math.inf
        results = None
        if args.resume and os.path.exists(latest_path):
            ckpt = load_checkpoint(latest_path)
            model.load_state_dict(ckpt['model'], strict=True)
            optimizer.load_state_dict(ckpt['optimizer'])
            lr_scheduler.load_state_dict(ckpt['scheduler'])
            if args.amp and ckpt.get('scaler'):
                scaler.load_state_dict(ckpt['scaler'])
            if 'rng_state' in ckpt:
                set_rng_state(ckpt['rng_state'])
            start_epoch = ckpt['epoch']
            best_score = ckpt['best_score']
            if start_epoch >= args.total_epochs:
                results = ckpt.get('results')
            print_fn('{}: resumed from {} (completed epoch {}, best I-AUROC {:.4f})'.format(
                args.item, latest_path, start_epoch, best_score))
        elif args.resume:
            print_fn('{}: --resume set but {} not found; starting from scratch'.format(args.item, latest_path))
        init_train_log(train_log_path, start_epoch)

        # Train
        for epoch in range(start_epoch, args.total_epochs):
            model.train()
            loss_list = []
            for img, _ in tqdm(train_dataloader, ncols=80):
                img = img.to(device)
                with torch.cuda.amp.autocast(enabled=args.amp):
                    en, de, g_loss = model(img)
                    loss = reconstruction_loss(en, de, args.soft_mining_y)
                    loss = loss + args.lambda_coh * g_loss
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm(trainable.parameters(), max_norm=0.1)
                scaler.step(optimizer)
                scaler.update()
                loss_list.append(loss.item())
                lr_scheduler.step()
            train_loss = np.mean(loss_list)
            print_fn('epoch [{}/{}], loss:{:.4f}'.format(epoch+1, args.total_epochs, train_loss))

            is_final = (epoch + 1) == args.total_epochs
            is_eval = is_final or (args.eval_interval > 0 and (epoch + 1) % args.eval_interval == 0)
            if not is_eval:
                append_train_log(train_log_path, epoch + 1, train_loss)
                continue

            # Intermediate evaluation must not change the training RNG stream
            rng_state = get_rng_state()
            results = evaluation_batch(model, test_dataloader, device, max_ratio=0.01, resize_mask=256)
            results = [float(v) for v in results]
            auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px = results
            print_fn(
                '{}: I-Auroc:{:.4f}, I-AP:{:.4f}, I-F1:{:.4f}, P-AUROC:{:.4f}, P-AP:{:.4f}, P-F1:{:.4f}, P-AUPRO:{:.4f}'.format(
                    args.item, auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px))
            set_rng_state(rng_state)
            append_train_log(train_log_path, epoch + 1, train_loss, results)

            if auroc_sp > best_score:
                best_score = auroc_sp
                torch.save({'epoch': epoch + 1, 'model': model.state_dict(), 'best_score': best_score,
                            'results': results}, best_path)
                print_fn('{}: new best I-AUROC {:.4f} at epoch {}'.format(args.item, best_score, epoch + 1))
            if is_final:
                torch.save(model.state_dict(), os.path.join(args.save_dir, args.save_name, args.item, 'model.pth'))
            torch.save({'epoch': epoch + 1, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'scheduler': lr_scheduler.state_dict(), 'best_score': best_score,
                        'scaler': scaler.state_dict(), 'rng_state': get_rng_state(),
                        'results': results}, latest_path)

        if results is None:
            # Resumed from a finished checkpoint without stored results: evaluate the loaded model
            results = [float(v) for v in evaluation_batch(model, test_dataloader, device, max_ratio=0.01, resize_mask=256)]
        return results
    elif args.phase == 'test':
        # Test
        model.load_state_dict(torch.load(os.path.join(args.save_dir, args.save_name, args.item, 'model.pth')), strict=True)
        model.eval()
        results = evaluation_batch(model, test_dataloader, device, max_ratio=0.01, resize_mask=256)
        return results



if __name__ == '__main__':
    os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
    parser = argparse.ArgumentParser(description='')

    # dataset info
    parser.add_argument('--dataset', type=str, default=r'MVTec-AD') # 'MVTec-AD' or 'VisA' or 'Real-IAD'
    parser.add_argument('--data_path', type=str, default=r'E:\IMSN-LW\dataset\mvtec_anomaly_detection')  # Replace it with your path.

    # save info
    parser.add_argument('--save_dir', type=str, default='./saved_results')
    parser.add_argument('--save_name', type=str, default='INP-Former-Single-Class')

    # model info
    parser.add_argument('--encoder', type=str, default='dinov2reg_vit_base_14') # 'dinov2reg_vit_small_14' or 'dinov2reg_vit_base_14' or 'dinov2reg_vit_large_14'
    parser.add_argument('--input_size', type=int, default=448)
    parser.add_argument('--crop_size', type=int, default=392)
    parser.add_argument('--INP_num', type=int, default=6)

    # training info
    parser.add_argument('--total_epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--phase', type=str, default='train')

    # ablation / runtime info (defaults reproduce the original CVPR 2025 setting)
    parser.add_argument('--lambda_coh', type=float, default=0.2)  # weight of the INP coherence loss (g_loss)
    parser.add_argument('--soft_mining_y', type=float, default=3.0)  # 0 = plain cosine loss, no gradient scaling
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--amp', action='store_true')  # torch.cuda.amp autocast + GradScaler
    parser.add_argument('--eval_interval', type=int, default=20)  # the final epoch is always evaluated; <=0 = final only
    parser.add_argument('--resume', action='store_true')  # resume each category from its latest.pth

    args = parser.parse_args()
    args.save_name = args.save_name + f'_dataset={args.dataset}_Encoder={args.encoder}_Resize={args.input_size}_Crop={args.crop_size}_INP_num={args.INP_num}'
    logger = get_logger(args.save_name, os.path.join(args.save_dir, args.save_name))
    print_fn = logger.info
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    # category info
    if args.dataset == 'MVTec-AD':
        # args.data_path = 'E:\IMSN-LW\dataset\mvtec_anomaly_detection' # '/path/to/dataset/MVTec-AD/'
        args.item_list = ['carpet', 'grid', 'leather', 'tile', 'wood', 'bottle', 'cable', 'capsule',
                 'hazelnut', 'metal_nut', 'pill', 'screw', 'toothbrush', 'transistor', 'zipper']
    elif args.dataset == 'VisA':
        # args.data_path = r'E:\IMSN-LW\dataset\VisA_pytorch\1cls'  # '/path/to/dataset/VisA/'
        args.item_list = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'macaroni1', 'macaroni2',
                 'pcb1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum']
    elif args.dataset == 'Real-IAD':
        # args.data_path = 'E:\IMSN-LW\dataset\Real-IAD'  # '/path/to/dataset/Real-IAD/'
        args.item_list = ['audiojack', 'bottle_cap', 'button_battery', 'end_cap', 'eraser', 'fire_hood',
                 'mint', 'mounts', 'pcb', 'phone_battery', 'plastic_nut', 'plastic_plug',
                 'porcelain_doll', 'regulator', 'rolled_strip_base', 'sim_card_set', 'switch', 'tape',
                 'terminalblock', 'toothbrush', 'toy', 'toy_brick', 'transistor1', 'usb',
                 'usb_adaptor', 'u_block', 'vcpill', 'wooden_beads', 'woodstick', 'zipper']

    result_list = []
    for item in args.item_list:
        args.item = item
        auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px = main(args)
        result_list.append([args.item, auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px])

    mean_auroc_sp = np.mean([result[1] for result in result_list])
    mean_ap_sp = np.mean([result[2] for result in result_list])
    mean_f1_sp = np.mean([result[3] for result in result_list])

    mean_auroc_px = np.mean([result[4] for result in result_list])
    mean_ap_px = np.mean([result[5] for result in result_list])
    mean_f1_px = np.mean([result[6] for result in result_list])
    mean_aupro_px = np.mean([result[7] for result in result_list])

    if args.phase == 'train':
        per_cat_path = os.path.join(args.save_dir, args.save_name, 'per_category_results.csv')
        write_per_category_csv(per_cat_path, [r[0] for r in result_list], [r[1:] for r in result_list])
        print_fn('Saved {}'.format(per_cat_path))

    print_fn(result_list)
    print_fn(
        'Mean: I-Auroc:{:.4f}, I-AP:{:.4f}, I-F1:{:.4f}, P-AUROC:{:.4f}, P-AP:{:.4f}, P-F1:{:.4f}, P-AUPRO:{:.4f}'.format(
            mean_auroc_sp, mean_ap_sp, mean_f1_sp,
            mean_auroc_px, mean_ap_px, mean_f1_px, mean_aupro_px))
