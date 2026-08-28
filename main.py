print('程序开始执行')

import torch
import pickle
import torch.nn.functional as F
from torch import nn,optim
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
print('工具包加载完成')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('训练设备：'+str(device))


class Minst_nn(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden1= nn.Linear(784,128)
        self.hedden2=nn.Linear(128,64)
        self.output=nn.Linear(64,10)
        self.Dropout=nn.Dropout(0.5)
    def forward(self,x):
        x=self.hidden1(x)
        x=F.relu(x)
        x=self.Dropout(x)
        x=self.hedden2(x)
        x=F.relu(x)
        x=self.Dropout(x)
        x=self.output(x)
        return x



def loss_batch(model,lossfunc,xb,yb,opt=None):
    xb = xb.to(device)
    yb = yb.to(device)
    loss=lossfunc(model(xb),yb)
    if opt is not None:
        loss.backward()  # 算的就是交叉熵损失
        opt.step()
        opt.zero_grad()
    return loss.item(),len(xb)        

def fit(epochs,model,loss_func,opt,train_loader,valid_loader=None):
    for epoch in range(epochs):
        model.train()
        # 每进行一次该循环即完成一个batch
        for xb,yb in train_loader:
            loss_batch(model,loss_func,xb,yb,opt)

        if valid_loader is not None:
            model.eval()
            with torch.no_grad():
                losses, nums = zip(
                    *[loss_batch(model, loss_func, xb, yb) for xb, yb in valid_loader]
                )
            val_loss = np.sum(np.multiply(losses, nums)) / np.sum(nums)
            print('epoch:'+str(epoch + 1), '验证集损失：'+str(val_loss), flush=True)

def get_model():
    model = Minst_nn().to(device)
    return model,optim.Adam(model.parameters(), lr=0.001)

loss_fn = F.cross_entropy
print('损失函数初始化完成')

with open(r'C:\Users\Lenovo\Desktop\科研\课程资料\Minist手写数字训练\mnist.pkl', 'rb') as f:
    (x_train, y_train), (x_valid, y_valid), (x_test, y_test) = pickle.load(
        f, encoding='latin1'
    )
print('数据集导入完成')

x_train = torch.tensor(x_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
x_valid = torch.tensor(x_valid, dtype=torch.float32)
y_valid = torch.tensor(y_valid, dtype=torch.long)
x_test = torch.tensor(x_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)
print('数据转换完成')

# 数据集较小，预先放入显存，避免每个 batch 重复进行 CPU-GPU 拷贝
x_train = x_train.to(device)
y_train = y_train.to(device)
x_valid = x_valid.to(device)
y_valid = y_valid.to(device)

batch_size = 4096
train_dataset = TensorDataset(x_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
valid_dataset = TensorDataset(x_valid, y_valid)
valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)
test_dataset = TensorDataset(x_test, y_test)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
print('batch打包完成,训练集大小：'+str(len(train_dataset))+'，验证集大小：'+str(len(valid_dataset))+'，测试集大小：'+str(len(test_dataset))+'，batch大小：'+str(batch_size))

print('开始训练')
model, opt = get_model()
fit(model=model, loss_func=loss_fn, opt=opt, train_loader=train_loader, valid_loader=valid_loader, epochs=30)  # 这个损失函数不一定是什么样子，所以也要传入

model_path = Path(__file__).with_name('mnist_model.pth')
torch.save(model.state_dict(), model_path)
print('模型已保存到：'+str(model_path))
print('训练完成')

print('开始验证')
num_right=0
for id in range(len(x_valid)):
    if id %1000==0 :
        print('验证进度'+str(id/100)+'%')
    pred = model(x_valid[id])
    true_label = y_valid[id]
    #print('running')    
    # 预测最大值下标
    pred_idx = torch.argmax(pred).item()
    pred_val = pred[pred_idx].item()
    
    # 判断y_valid是one‑hot还是直接类别数字
    if len(true_label.shape) > 0:
        true_idx = torch.argmax(true_label).item()
    else:
        true_idx = true_label.item()
    if pred_idx == true_idx:
        num_right+=1
print(num_right/len(x_valid))