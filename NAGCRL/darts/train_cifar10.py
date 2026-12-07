import os
import sys
import time
import glob
import numpy as np
import torch
import utils
import logging
import argparse
import torch.nn as nn
import genotypes
import torch.utils
import torchvision.datasets as dset
import torch.backends.cudnn as cudnn
from matplotlib import pyplot as plt

from torch.autograd import Variable
from model import NetworkCIFAR as Network


from cmu import CrossEntropyLoss


parser = argparse.ArgumentParser("cifar")
parser.add_argument('--data', type=str, default='', help='location of the data corpus')
parser.add_argument('--batch_size', type=int, default=96, help='batch size') #96
parser.add_argument('--learning_rate', type=float, default=0.025, help='init learning rate') #0.025
parser.add_argument('--momentum', type=float, default=0.9, help='momentum')
parser.add_argument('--weight_decay', type=float, default=3e-4, help='weight decay') #3e-4
parser.add_argument('--report_freq', type=float, default=50, help='report frequency')
parser.add_argument('--gpu', type=int, default=1, help='gpu device id')
parser.add_argument('--epochs', type=int, default=600, help='num of training epochs')
parser.add_argument('--init_channels', type=int, default=36, help='num of init channels')
parser.add_argument('--layers', type=int, default=20, help='total number of layers')
parser.add_argument('--model_path', type=str, default='saved_models', help='path to save the model')
parser.add_argument('--auxiliary', action='store_true', default=True, help='use auxiliary tower') #True
parser.add_argument('--auxiliary_weight', type=float, default=0.4, help='weight for auxiliary loss')
parser.add_argument('--cutout', action='store_true', default=True, help='use cutout')  #True
parser.add_argument('--cutout_length', type=int, default=16, help='cutout length')
parser.add_argument('--drop_path_prob', type=float, default=0.2, help='drop path probability')
parser.add_argument('--save', type=str, default='CIFAR_3', help='experiment name')
parser.add_argument('--save_1', type=str, default='CIFAR_3', help='experiment name')
parser.add_argument('--seed', type=int, default=5, help='random seed')
parser.add_argument('--arch', type=str, default='CIFAR_3', help='which architecture to use')
parser.add_argument('--grad_clip', type=float, default=5, help='gradient clipping')
parser.add_argument('--autoaug', default='fa_reduced_cifar10', type=str) #fa_reduced_imagenet
args = parser.parse_args()

args.save = 'NAL_DARTS_BRP_V10_CIFAR10test-{}-{}'.format(args.save, time.strftime("%Y%m%d-%H%M%S"))
utils.create_exp_dir(args.save, scripts_to_save=glob.glob('*.py'))

log_format = '%(asctime)s %(message)s'
logging.basicConfig(stream=sys.stdout, level=logging.INFO,
    format=log_format, datefmt='%m/%d %I:%M:%S %p')
fh = logging.FileHandler(os.path.join(args.save, 'log.txt'))
fh.setFormatter(logging.Formatter(log_format))
logging.getLogger().addHandler(fh)

CIFAR_CLASSES = 10


def main():
  if not torch.cuda.is_available():
    logging.info('no gpu device available')
    sys.exit(1)

  np.random.seed(args.seed)
  torch.cuda.set_device(args.gpu)
  cudnn.benchmark = True
  torch.manual_seed(args.seed)
  cudnn.enabled=True
  torch.cuda.manual_seed(args.seed)
  logging.info('gpu device = %d' % args.gpu)
  logging.info("args = %s", args)

  genotype = eval("genotypes.%s" % args.arch)
  model = Network(args.init_channels, CIFAR_CLASSES, args.layers, args.auxiliary, genotype)
  model = model.cuda()


  # criterion = nn.CrossEntropyLoss()
  # criterion = criterion.cuda()
  criterion = CrossEntropyLoss(True).cuda()

  optimizer = torch.optim.SGD(
      model.parameters(),
      args.learning_rate,
      momentum=args.momentum,
      weight_decay=args.weight_decay
      )

  

  train_transform, valid_transform = utils._auto_data_transforms_cifar10(args)
  # train_transform, valid_transform = utils._data_transforms_cifar10(args)
  # if args.autoaug == 'fa_reduced_cifar10':
  #   train_transform.transforms.insert(0, Augmentation(fa_reduced_cifar10()))
  train_data = dset.CIFAR10(root=args.data, train=True, download=True, transform=train_transform)
  valid_data = dset.CIFAR10(root=args.data, train=False, download=True, transform=valid_transform)

  train_queue = torch.utils.data.DataLoader(
    utils.CutMix(train_data, 10,
           beta=1.0, prob=0.5, num_mix=1),
    batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=32)

  valid_queue = torch.utils.data.DataLoader(
      valid_data, batch_size=args.batch_size, shuffle=False, pin_memory=True, num_workers=32)

  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, float(args.epochs))

  best_acc = 0.0

  best_epoch = 0
  epoch_plt = []
  acc_plt = []

  for epoch in range(args.epochs):
    scheduler.step()
    logging.info('epoch %d lr %e', epoch, scheduler.get_lr()[0])
    model.drop_path_prob = args.drop_path_prob * epoch / args.epochs
   
    train_acc, train_obj = train(train_queue, model, criterion, optimizer)
    logging.info('train_acc %f', train_acc)

    valid_acc, valid_obj = infer(valid_queue, model, criterion)
    logging.info('valid_acc %f', valid_acc)

   
    if valid_acc > best_acc:
      best_acc = valid_acc
      best_epoch = epoch
      print('this model is the best')
      torch.save(
        {'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict()},
        os.path.join(args.save, 'top1.pt'))
    print('current best acc is', best_acc)

    epoch_plt.append(epoch)
    acc_plt.append(best_acc)
    logging.info('best_acc: %f %d', best_acc, best_epoch)

    utils.save(model, os.path.join(args.save, 'weights.pt'))

 

  plt.figure(figsize=(10, 10))
  plt.plot(epoch_plt, acc_plt, label='CDP', color='#54B345')
  plt.xlabel('Epoch') 
  plt.ylabel('Validation Accuracy')  
  plt.title('Validation Accuracy over Epochs') 
  plt.legend(loc='lower right')  
 
  plt.savefig('/home/xiejr/acc_cdp.pdf', format='pdf', dpi=300, bbox_inches='tight')
  plt.show() 
  #


def train(train_queue, model, criterion, optimizer):
  objs = utils.AvgrageMeter()
  top1 = utils.AvgrageMeter()
  top5 = utils.AvgrageMeter()
  model.train()

  loss_list = []
  for step, (input, target) in enumerate(train_queue):
    # inputs = F.interpolate(inputs, size=args.img_size, mode='bicubic', align_corners=False)
    input = Variable(input).cuda(non_blocking=True)
    # target = Variable(target).cuda(async=True)
    target = Variable(target).cuda(non_blocking=True)

    optimizer.zero_grad()
    logits, logits_aux = model(input)
    loss = criterion(logits, target)
    loss_list.append(loss)
    if args.auxiliary:
      loss_aux = criterion(logits_aux, target)
      loss += args.auxiliary_weight*loss_aux
    loss.backward()
    nn.utils.clip_grad_norm(model.parameters(), args.grad_clip)
    optimizer.step()

    tmp = []
    for i in range(target.shape[0]):
      tmp.append(target[i].argmax())
    tmp = torch.tensor(tmp)
    tmp = Variable(tmp).cuda()
    target = tmp
    # if len(target.size()) == 1:
    prec1, prec5 = utils.accuracy(logits, target, topk=(1, 5))
    # prec1, prec5 = utils.accuracy(logits, target, topk=(1, ))
    n = input.size(0)
    objs.update(loss.item(), n)
    top1.update(prec1.item(), n)
    top5.update(prec5.item(), n)
    # else:
    #   n = input.size(0)
    #   # objs.update(loss.data[0], n)
    #   objs.update(loss.item(), n)
    if step % args.report_freq == 0:
      logging.info('train %03d %e %f %f', step, objs.avg, top1.avg, top5.avg)
      # logging.info('train %03d %e', step, objs.avg)



  return top1.avg, objs.avg


def infer(valid_queue, model, criterion):
  objs = utils.AvgrageMeter()
  top1 = utils.AvgrageMeter()
  top5 = utils.AvgrageMeter()
  model.eval()
  with torch.no_grad():
    for step, (input, target) in enumerate(valid_queue):
      input = Variable(input, volatile=True).cuda(non_blocking=True)
      # target = Variable(target, volatile=True).cuda(async=True)
      target = Variable(target, volatile=True).cuda(non_blocking=True)

      logits, _ = model(input)
      loss = criterion(logits, target)

      prec1, prec5 = utils.accuracy(logits, target, topk=(1, 5))
      n = input.size(0)
      # objs.update(loss.data[0], n)
      # top1.update(prec1.data[0], n)
      # top5.update(prec5.data[0], n)
      objs.update(loss.item(), n)
      top1.update(prec1.item(), n)
      top5.update(prec5.item(), n)

      if step % args.report_freq == 0:
        logging.info('valid %03d %e %f %f', step, objs.avg, top1.avg, top5.avg)

  return top1.avg, objs.avg


if __name__ == '__main__':
  main()

