#### 一、NLP 导论
**自然语言处理(NLP)指让计算机”理解“并”使用“我们日常使用的语言**
##### 1.1 NLP 常见任务

**文本分类**
对**整个文本**进行判断或归类。
- 情感分析（判断评论是正面/负面）
- 垃圾邮件识别
- 新闻主题分类

**序列标志**
对一段文本中的**每一个词或字**打上标签
- 命名实体识别（找人名、地名、手机号码等）

**文本生成**
根据已有内容生成新的自然语言文本
- 自动写作
- 摘要生成
- 智能回复
- 对话系统

**信息抽取**
从一段文本中提取出结构化的信息
- 给一段文本，一个问题，从中抽取答案

**文本转换**
将文本转换为另一种形式
- 机器翻译
- 摘要生成

##### 1.2 深度学习模型

**RNN循环神经网络**

**LSTM长短时记忆网络**

**GRU门控循环单元**

**Transformer架构**

#### 二、环境配置

**依赖说明**：
- pytorch：主要用于模型构建、训练与推理
- jieba：高效的**中文分词工具**，对中文文本进行分词预处理
- gensim：**训练词向量模型**，提升模型对词语语义关系的理解
- transfomers：用于加载和微调BERT等主流模型
- datasets：Huggingface提供的数据处理库，**用于加载和预处理大规模数据**
- TensorBoard：**可视化工具**，用于展示训练过程中的损失函数等指标变化
- tqdm：**显示进度条**
- Jupyter Notebook：**交互式开发环境**，用于编写、测试和可视化模型代码与实验过程

**创建conda环境**
```
conda create -n nlp python=3.12
conda activate nlp
```
**Pytorch安装**
`nvidia-smi查看CUDA版本`
[点击选择安装](https://pytorch.org/get-started/locally/)
```
pip install ...
```
**按照其余依赖**
```
pip install jieba gensim transformers datasets tensorboard tqdm jupyter
```


