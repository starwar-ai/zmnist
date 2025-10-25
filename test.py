import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt

# 1. 定义与训练时相同的模型结构
class ConvNet(nn.Module):
    def __init__(self):
        super(ConvNet, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.fc = nn.Linear(7*7*32, 10)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.reshape(out.size(0), -1)
        out = self.fc(out)
        return out

# 2. 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'训练设备：{device}')

# 3. 加载模型
model = ConvNet().to(device)
model.load_state_dict(torch.load('mnist_model.pth', map_location=device))
model.eval()  # 设置为评估模式

# 4. 定义数据预处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# 5. 方法1：测试集上的批量预测
def test_model():
    test_dataset = torchvision.datasets.MNIST(root='./data', 
                                            train=False, 
                                            transform=transform,
                                            download=True)
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, 
                                             batch_size=100, 
                                             shuffle=False)
    
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    print(f'测试集准确率: {100 * correct / total}%')

# 6. 方法2：单张图像预测
def predict_single_image(image_path):
    # 加载和预处理图像
    image = Image.open(image_path).convert('L')  # 转换为灰度图像
    image = image.resize((28, 28))  # 调整为28x28
    image = transform(image).unsqueeze(0)  # 添加batch维度
    
    # 预测
    image = image.to(device)
    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)
    
    # 显示图像和预测结果
    plt.imshow(image.cpu().squeeze(), cmap='gray')
    plt.title(f'预测数字: {predicted.item()}')
    plt.axis('off')
    plt.show()
    print(f'预测数字: {predicted.item()}')

# 7. 执行测试
if __name__ == "__main__":
    # 测试整个测试集
    #print("测试整个MNIST测试集：")
    #test_model()
    
    # 测试单张图像（需要提供一张28x28灰度图像）
    predict_single_image('sample-2.png')
    # 请将 'path_to_your_image.png' 替换为实际图像路径
