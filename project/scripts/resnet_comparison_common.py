"""Shared setup for the frozen-vs-layer4 ResNet18 comparison."""
import os,json,random
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.utils.data import Dataset
from torchvision.models import resnet18,ResNet18_Weights
from PIL import Image
from experiment_utils import ROOT,load_data,sha
os.environ.setdefault('TORCH_HOME',str(ROOT/'.cache/torch'))
CONFIG={'seed':20261211,'weights':'ResNet18_Weights.IMAGENET1K_V1','head':'fixed train-only embedding standardization followed by Linear(512,2)','target':'same AEQD kilometers; subtract training mean and divide both axes by one training RMS coordinate standard deviation','loss':'MSE on scaled metric targets','optimizer':'AdamW','warmup_epochs':5,'warmup_head_lr':0.001,'head_lr':0.0001,'layer4_lr':0.00001,'weight_decay':0.0001,'max_comparison_epochs':20,'early_stopping_patience':5,'selection':'lowest validation median distance, including common warmup endpoint as epoch 0; first wins ties','batchnorm':'all running statistics AND affine parameters frozen','augmentation':'none; official resize256/center crop224/ImageNet normalization unchanged','batch_policy':'choose 32 or 64 by short full-image partial-training benchmark throughput; same batch size for both arms','cache_policy':'float32 outputs of frozen layer3 prefix may be reused exactly; frozen arm uses equivalent existing pooled embeddings','device':'MPS if available, else CPU','single_seed_runs':1}
DEST=ROOT/'results/resnet_comparison_v1'
def seed_everything():
 random.seed(CONFIG['seed']);np.random.seed(CONFIG['seed']);torch.manual_seed(CONFIG['seed']);torch.set_num_threads(6)
def sync(device):
 if device=='mps':torch.mps.synchronize()
def scaling(data):
 mean=data['Xtrain'].mean(axis=0);std=data['Xtrain'].std(axis=0);std=np.where(std==0,1,std)
 center=data['ytrain'].mean(axis=0);scale=float(np.sqrt(np.mean(np.var(data['ytrain'],axis=0))))
 return mean,std,center,scale
class GeoResNet(nn.Module):
 def __init__(self,x_mean,x_scale):
  super().__init__();self.backbone=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1);self.backbone.fc=nn.Identity()
  self.register_buffer('x_mean',torch.as_tensor(x_mean,dtype=torch.float32));self.register_buffer('x_scale',torch.as_tensor(x_scale,dtype=torch.float32));self.head=nn.Linear(512,2)
 def prefix(self,x):
  b=self.backbone;x=b.maxpool(b.relu(b.bn1(b.conv1(x))));return b.layer3(b.layer2(b.layer1(x)))
 def pooled(self,x):return self.backbone.avgpool(self.backbone.layer4(x)).flatten(1)
 def from_features(self,x):return self.head((x-self.x_mean)/self.x_scale)
 def from_prefix(self,x):return self.from_features(self.pooled(x))
 def forward(self,x):return self.from_features(self.backbone(x))
def configure(model,mode):
 for p in model.parameters():p.requires_grad_(False)
 for p in model.head.parameters():p.requires_grad_(True)
 if mode=='partial':
  for p in model.backbone.layer4.parameters():p.requires_grad_(True)
 for module in model.modules():
  if isinstance(module,nn.BatchNorm2d):
   module.eval()
   for p in module.parameters():p.requires_grad_(False)
def train_mode(model):
 model.train()
 for module in model.modules():
  if isinstance(module,nn.BatchNorm2d):module.eval()
def optimizer_for(model,mode,head_lr):
 groups=[{'params':list(model.head.parameters()),'lr':head_lr}]
 if mode=='partial':groups.append({'params':[p for p in model.backbone.layer4.parameters() if p.requires_grad],'lr':CONFIG['layer4_lr']})
 return torch.optim.AdamW(groups,weight_decay=CONFIG['weight_decay'])
class Images(Dataset):
 def __init__(self,data,indices,targets=None):self.data=data;self.indices=indices;self.transform=ResNet18_Weights.IMAGENET1K_V1.transforms();self.targets=targets
 def __len__(self):return len(self.indices)
 def __getitem__(self,k):
  i=self.indices[k]
  with Image.open(ROOT/'data/images/train'/(self.data['split'][i]['id']+'.jpg')) as im:x=self.transform(im.convert('RGB'))
  if self.targets is None:return x
  return x,torch.as_tensor(self.targets[k],dtype=torch.float32)
def initialize_config():
 DEST.mkdir(parents=True,exist_ok=True)
 p=DEST/'config.json'
 if p.exists():assert json.loads(p.read_text())==CONFIG,'Do not silently change a predeclared comparison'
 else:p.write_text(json.dumps(CONFIG,indent=2))
