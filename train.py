from data import *
from utils.augmentations import SSDAugmentation
from layers.modules import MultiBoxLoss
from ssd import build_ssd
import os
import sys
import time
import torch
from torch.autograd import Variable
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
import torch.nn.init as init
import torch.utils.data as data
import numpy as np
import argparse
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from utils.utils import progress_bar
import cupy as cp
import random
import logging
from logging.handlers import RotatingFileHandler
import json
from datetime import datetime

def str2bool(v):
    return v.lower() in ("yes", "true", "t", "1")


parser = argparse.ArgumentParser(
    description='Single Shot MultiBox Detector Training With Pytorch')
train_set = parser.add_mutually_exclusive_group()
parser.add_argument('--dataset', default='VOC', choices=['VOC', 'COCO'],
                    type=str, help='VOC or COCO')
#parser.add_argument('--dataset_root', default=VOC_ROOT,
#                    help='Dataset root directory path')
parser.add_argument('--basenet', default='vgg16_reducedfc.pth',
                    help='Pretrained base model')
parser.add_argument('--batch_size', default=32, type=int,
                    help='Batch size for training')
parser.add_argument('--resume', default=None, type=str,
                    help='Checkpoint state_dict file to resume training from')
#parser.add_argument('--start_iter', default=0, type=int,
#                    help='Resume training at this iter')
parser.add_argument('--num_workers', default=4, type=int,
                    help='Number of workers used in dataloading')
#parser.add_argument('--cuda', default=True, type=str2bool,
#                    help='Use CUDA to train model')
parser.add_argument('--lr', '--learning-rate', default=1e-3, type=float,
                    help='initial learning rate')
parser.add_argument('--momentum', default=0.9, type=float,
                    help='Momentum value for optim')
parser.add_argument('--weight_decay', default=5e-4, type=float,
                    help='Weight decay for SGD')
#parser.add_argument('--gamma', default=0.1, type=float,
#                    help='Gamma update for SGD')
#parser.add_argument('--visdom', default=False, type=str2bool,
#                    help='Use visdom for loss visualization')
parser.add_argument('--save_folder', default='weights/',
                    help='Directory for saving checkpoint models')
args = parser.parse_args()


if torch.cuda.is_available():
    torch.set_default_dtype(torch.float32)
else:
    torch.set_default_dtype(torch.float32)
    
if not os.path.exists(args.save_folder):
    os.mkdir(args.save_folder)



def remove_redudant(imgs, labels):
    #print(imgs.shape)
    #print(labels)
    
    sel = []
    targets = []
    for i in range(len(labels)):
        if labels[i].shape[0] != 0:
            sel.append(i)
            targets.append(labels[i])
    return imgs[sel,:,:],targets

def get_lvec(labels):
    results = np.zeros(24)
    
    for i in labels:
        results[int(i)] += 1
    
    return results

def eval_metric(pre,trul,tp):
    precision = tp/pre
    precision[np.isnan(precision)]=0
    precision[precision>1]=1
    
    recall = tp/trul
    recall[np.isnan(recall)] = 0
    recall[recall>1] = 1
    
    return precision, recall

def rg(val,factor):
    
    if val < 0:
        val = 0
    
    if val > 1:
        val = 1
    
    return int(val * factor)

def rotate_sample(sample,rotation, reverse = False):

    if reverse:
        if rotation == 1:
            sample = np.rot90(sample, -2, (0,1)).copy()  
        elif rotation == 2:
            sample = np.rot90(sample, -1, (0,1)).copy()  
        elif rotation == 3:
            sample = np.rot90(sample, -1, (1,0)).copy()  
        elif rotation == 4:
            sample = np.rot90(sample, -1, (2,0)).copy()  
        elif rotation == 5:
            sample = np.rot90(sample, -1, (0,2)).copy() 
    else:
        if rotation == 1:
            sample = np.rot90(sample, 2, (0,1)).copy()  
        elif rotation == 2:
            sample = np.rot90(sample, 1, (0,1)).copy()  
        elif rotation == 3:
            sample = np.rot90(sample, 1, (1,0)).copy()  
        elif rotation == 4:
            sample = np.rot90(sample, 1, (2,0)).copy()  
        elif rotation == 5:
            sample = np.rot90(sample, 1, (0,2)).copy() 
        
    return sample

def val(net, criterion):
    
    
    dataset = VOCDetection(None, transform=SSDAugmentation(cfg['min_dim'],MEANS,'val'),phase='val')
    data_loader = data.DataLoader(dataset, 1,num_workers=1,collate_fn=detection_collate,pin_memory=True)
    
    data_size = len(dataset)
    
    batch_iterator = iter(data_loader)
  
    loss_all = 0
    
    with torch.no_grad():
        for step in range(0, data_size):
            images, targets = next(batch_iterator)
            
            images = Variable(images.cuda())
            with torch.no_grad():
                targets = [ann.cuda() for ann in targets]
            
            
            out = net(images)
            loss_l, loss_c = criterion(out, targets)
            loss = loss_l + loss_c
            
            loss_all = loss_all + loss.data
  
            progress_bar(step, data_size, ' avg loss %.4f' % (loss_all/step))
      
    return loss_all/data_size
        


def tensor_to_float(val):
    
    if val < 0:
        val = 0
    
    if val > 1:
        val = 1
    
    return float(val)



def set_lr(lr,optimizer):
    for g in optimizer.param_groups:
        g['lr'] = args.lr
  

def setup_logger():
    # Create logs directory if it doesn't exist
    if not os.path.exists('logs'):
        os.makedirs('logs')
    
    # Create a timestamp for the log file
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = f'logs/training_{timestamp}.log'
    
    # Configure logging format
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Setup file handler with rotation (max 50MB per file, keep 5 backup files)
    file_handler = RotatingFileHandler(
        log_file, maxBytes=50*1024*1024, backupCount=5
    )
    file_handler.setFormatter(formatter)
    
    # Setup console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    
    # Setup logger
    logger = logging.getLogger('SSDNet')
    logger.setLevel(logging.INFO)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

def log_metrics(logger, epoch, iteration, metrics):
    """Log training metrics in a structured format"""
    metrics['epoch'] = epoch
    metrics['iteration'] = iteration
    metrics['timestamp'] = datetime.now().isoformat()
    
    # Log as JSON for easy parsing
    logger.info(f"METRICS: {json.dumps(metrics)}")

def train():
    # Setup logging
    logger = setup_logger()
    logger.info("\n" + "="*50)
    logger.info("Starting new training session")
    
    logger.info("\n=== Training Configuration ===")
    args.dataset = 'VOC'
    args.resume = 'vocinit'
    args.batch_size = 64   # Increased from 16 to 32
    args.num_workers = 2
    
    # Check CUDA availability
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        logger.info("\n=== CUDA Configuration ===")
        logger.info(f"CUDA Device: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA Memory Allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
        torch.cuda.empty_cache()  # Clear cache before training
    else:
        logger.warning("\nWARNING: CUDA is not available. Training will proceed on CPU.")
    
    logger.info(f"\nDevice being used: {device}")
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Batch Size: {args.batch_size}")
    logger.info(f"Number of Workers: {args.num_workers}")
    
    # Build network
    logger.info("\n=== Building Network ===")
    ssd_net = build_ssd(cfg['min_dim'], cfg['num_classes'])
    logger.info(f"Input dimension: {cfg['min_dim']}")
    logger.info(f"Number of classes: {cfg['num_classes']}")
    net = ssd_net

    try:
        net = torch.nn.DataParallel(ssd_net)
        net = net.to(device)
        if device.type == 'cuda':
            cudnn.benchmark = True
            torch.backends.cudnn.deterministic = True  # For reproducibility
    except RuntimeError as e:
        logger.error(f"Error moving model to {device}: {e}")
        logger.info("Falling back to CPU")
        device = torch.device('cpu')
        net = net.to(device)

    # Load weights
    if args.resume == 'vocinit':
        args.resume = 'weights/base/ssd_300_VOC0712.pth'
        logger.info('\n=== Loading pretrained weights ===')
        logger.info('Loading weights from: {}'.format(args.resume))
        
        ssd_net.extras.apply(weights_init)
        ssd_net.loc.apply(weights_init)
        ssd_net.conf.apply(weights_init)
        
        ssd_net.load_weights(args.resume, True)
    elif args.resume == 'ours':
        args.resume = 'weights/VOC.pth' 
        logger.info('\n=== Loading checkpoint ===')
        logger.info('Loading checkpoint from: {}'.format(args.resume))
        ssd_net.load_weights(args.resume, False)
    else:   
        logger.info('\n=== Initializing weights randomly ===')
        ssd_net.vgg.apply(weights_init)
        ssd_net.extras.apply(weights_init)
        ssd_net.loc.apply(weights_init)
        ssd_net.conf.apply(weights_init)

    optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    criterion = MultiBoxLoss(cfg['num_classes'], 0.5, 6, device=device).to(device)
    
    net.train()
    logger.info("\n=== Starting Training ===")
    logger.info("Training for 100 epochs")
    
    valloss = float('inf')
    best_epoch = -1
    start_time = time.time()
    step_index = 0
    
    try:
        for epoch in range(100):  
            dataset = VOCDetection(None, transform=SSDAugmentation(cfg['min_dim'],MEANS), phase = 'train')
            data_loader = data.DataLoader(dataset, args.batch_size,
                                        num_workers=args.num_workers,
                                        collate_fn=detection_collate,
                                        pin_memory=True if device.type == 'cuda' else False)
            
            logger.info(f'\nEpoch {epoch+1}/100')
            logger.info(f'Dataset size: {len(dataset)} images')
            logger.info(f'Number of batches: {len(data_loader)}')
            
            loss_all = 0
            
            for iteration, (images, targets) in enumerate(data_loader):
                images, targets = remove_redudant(images,targets)
                images = images.to(device)
                
                with torch.no_grad():
                    targets = [ann.to(device) for ann in targets]
                
                # Clear cache periodically
                if device.type == 'cuda' and iteration % 50 == 0:
                    torch.cuda.empty_cache()
                
                out = net(images)
                optimizer.zero_grad()
                loss_l, loss_c = criterion(out, targets)
                loss = loss_l + loss_c
                loss.backward()
                optimizer.step()
                
                loss_all += loss.item()
                
                if iteration in cfg['lr_steps']:
                    step_index += 1
                    adjust_learning_rate(optimizer, args.lr, 0.1, step_index)
                
                if iteration % 50 == 0:
                    avg_loss = loss_all / (iteration + 1)
                    metrics = {
                        'loss': loss.item(),
                        'avg_loss': avg_loss,
                        'loss_localization': loss_l.item(),
                        'loss_classification': loss_c.item(),
                        'learning_rate': args.lr,
                        'time_elapsed': time.time() - start_time
                    }
                    
                    if device.type == 'cuda':
                        mem_allocated = torch.cuda.memory_allocated(0) / 1024**2
                        metrics['gpu_memory_mb'] = mem_allocated
                        logger.info(f'GPU Memory: {mem_allocated:.1f}MB || ')
                    
                    log_metrics(logger, epoch + 1, iteration, metrics)
                    logger.info(f'Iteration {iteration}/{len(data_loader)} || '
                              f'Loss: {loss.item():.4f} || '
                              f'Average Loss: {avg_loss:.4f} || '
                              f'Time: {time.time() - start_time:.1f}s')
                
                if iteration % 500 == 0 and iteration > 0:
                    logger.info("\n=== Validation ===")
                    curloss = val(net, criterion)
                    if valloss > curloss:
                        save_path = os.path.join(args.save_folder, f'{args.dataset}_epoch_{epoch+1}.pth')
                        torch.save(ssd_net.state_dict(), save_path)
                        valloss = curloss
                        best_epoch = epoch + 1
                        logger.info(f'New best model saved! (Epoch {epoch+1}, Loss: {curloss:.4f})')
                        logger.info(f'Model saved to: {save_path}')
                    
                    logger.info(f'Best model so far: Epoch {best_epoch}, Loss: {valloss:.4f}')
                    logger.info(f"Total training time: {time.time() - start_time:.1f} seconds")
                    
    except RuntimeError as e:
        logger.error(f"\nError during training: {e}")
        if "out of memory" in str(e):
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            logger.error("Suggestion: Try reducing batch size or image dimensions")
    except KeyboardInterrupt:
        logger.info("\nTraining interrupted by user")
    except Exception as e:
        logger.exception("Unexpected error occurred during training")
    finally:
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        logger.info(f"\nTraining finished. Total time: {time.time() - start_time:.1f} seconds")
        
        # Log final training statistics
        final_stats = {
            'total_epochs_completed': epoch + 1,
            'best_validation_loss': valloss,
            'best_epoch': best_epoch,
            'total_training_time': time.time() - start_time,
            'final_learning_rate': args.lr
        }
        logger.info(f"Final Training Statistics: {json.dumps(final_stats, indent=2)}")

def xavier(param):
    init.xavier_uniform_(param)


def weights_init(m):
    if isinstance(m, nn.Conv2d):
        xavier(m.weight.data)
        m.bias.data.zero_()



if __name__ == '__main__':
    train()
