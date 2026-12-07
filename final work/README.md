# 小购：中文购物 FAQ 自动问答系统

基于字符级 TextCNN 的本地电商客服 FAQ 演示。输入购物问题后，模型预测 15 类意图并返回对应 FAQ 答案；低置信度问题会提示换一种说法，并展示可能相关的问题。系统提供 TF-IDF + 逻辑回归基线和独立测试集评估。

## 运行环境

- Python 3.10+
- CPU 可运行；无需显卡或在线模型服务
- Windows PowerShell 示例命令如下

## 安装和运行

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py
python app.py
```

浏览器打开 <http://127.0.0.1:5000>。首次使用需先运行训练命令以生成 `artifacts/textcnn.pt`；训练也会生成指标、分类报告、混淆矩阵及网络结构图。

也可以通过接口测试：

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:5000/api/ask `
  -Method Post -ContentType 'application/json; charset=utf-8' `
  -Body '{"question":"我的快递到哪里了？"}'
```

## 项目结构

```text
app.py                    Flask 网页和 JSON 问答接口
faqbot/data.py            数据校验、数据集划分、字符编码
faqbot/model.py           TextCNN 模型定义
faqbot/service.py         模型加载和 FAQ 推理
data/faq.json             自主整理的中文 FAQ 数据
train.py                  TextCNN 训练、基线对比、评估和图表
templates/index.html      中文聊天页面
static/style.css          页面样式
tests/test_faqbot.py      数据、模型和 HTTP 接口测试
报告.md                   作业报告源文件
大作业报告.docx            可编辑的 Word 报告
```

## 数据与实验结果

`data/faq.json` 包含 15 个购物意图、300 条人工整理的问句（每个意图 20 条），FAQ 答案也由本项目编写。不是从公开数据集下载；数据用 UTF-8 JSON 保存。划分为训练 210 条、验证 30 条、测试 60 条；按意图分层，随机种子 42。词表只用训练集建立，问题按中文字符切分，截断或补齐到 64 字符。

在 Python 3.12.9、CPU 环境中测得：

| 模型 | 测试准确率 | Macro-F1 |
|---|---:|---:|
| TextCNN | 81.67% | 0.7999 |
| 字符级 TF-IDF + 逻辑回归 | 83.33% | 0.8355 |

该小样本实验中，基线略优，因此不能据此声称 TextCNN 效果更好。测试集仅 60 条，量化结果适合课程演示，不代表生产环境效果。重新运行训练会覆盖 `artifacts/` 内的结果。

```powershell
python -m unittest discover -s tests -v
```

## 提交说明

课程 PDF 要求提交 Word/PDF 报告和演示视频。此项目提供可编辑 Word 报告；按要求不制作视频 demo。提交时请自行补充学号、姓名及 Git 仓库链接，并根据课程要求决定是否另行录制视频。
