###### **Python中class类中的一些常用方法类型：**



1\.**实例方法**：第一个参数是self，表示当前对象，且实例方法可以访问并修改对象属性

def study(self,name):

&#x09;self.name=name



2**.类方法(classmethod)**:使用 @classmethod，第一个参数通常写成 cls，表示当前类。

常用于创建对象

class Student:

&#x20;   def \_\_init\_\_(self, name, age):

&#x20;       self.name = name

&#x20;       self.age = age



&#x20;   @classmethod

&#x20;   def from\_string(cls, text):

&#x20;       name, age = text.split(",")

&#x20;       return cls(name, int(age))



student = Student.from\_string("小明,18")



3\.**静态方法：**使用 @staticmethod，不需要 self 或 cls。

本质上类似普通函数，只是放在类中，表示该功能属于这个类

class Math:

&#x20;   @staticmethod

&#x20;   def add(a, b):

&#x20;       return a + b



result = Math.add(10, 20)



4\.**抽象方法:**使用 @abstractmethod，要求子类必须实现这个方法

from abc import ABC, abstractmethod



class Animal(ABC):

&#x20;   @abstractmethod

&#x20;   def speak(self):

&#x20;       pass



class Dog(Animal):

&#x20;   def speak(self):

&#x20;       print("汪汪")



5\.**\_\_call\_\_方法**：让类能够像函数一样被使用。

class A:

&#x20;   def \_\_call\_\_(self, x):

&#x20;       return x \* 2

a = A()

print(a(3))





###### **为什么编码器使用起来就是直接得到全部的上下文向量和输出，而解码器却只能使用for循环才能将全部解码**



* 编码器的输入是一整个序列，而解码器的输入是一个token
* 解码器需要自回归，即下一次预测需要用到当前预测结果（训练阶段）





###### **为什么预训练阶段能使用未标注语料进行训练语言模型**



* 预训练阶段，模型的任务是学会如何理解词汇、上下文等通用语言规律
* 即使未标注语料本身不具备标签，但是可以通过预测将语料进行截取，使用前文预测后文，使用两边的词预测中间的方式，训练语言模型的通用能力















































