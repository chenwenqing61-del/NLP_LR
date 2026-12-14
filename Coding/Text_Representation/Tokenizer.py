'''
jieba精确模式实例
cut与lcut的使用
'''
# import jieba
# text = "小明毕业于北京大学计算机系"
# words_generator = jieba.cut(text)
# words_list = jieba.lcut(text)
# print(words_generator)
# for word in words_generator:
#     print(word)

# print(words_list)


'''
jieba全模式实例
配置cut_all参数为True
'''
# import jieba
# text = "小明毕业于北京大学计算机系"
# words_generator = jieba.cut(text,cut_all=True)
# for word in words_generator:
#     print(word)
# words_list = jieba.lcut(text,cut_all=True)
# print(words_list)

'''
jieba搜索引擎模式实例
使用cut_for_search方法与lcut_for_search方法
'''
# import jieba
# text = "小明毕业于北京大学计算机系"
# words_generator = jieba.cut_for_search(text)
# for word in words_generator:
#     print(word)
# words_list = jieba.lcut_for_search(text)
# print(words_list)

'''
自定义词典:用于补充jieba词库中没有的词语
使用jieba.load_userdict()方法加载自定义词典
jieba.add_word(word,freq,tag)方法添加自定义词语
jieba.del_word(word)方法删除自定义词语
'''
# import jieba

# jieba.load_userdict('dict.txt')
# words_list = jieba.lcut("随着云计算技术的普及，越来越多企业开始采用云原生架构来部署服务，并借助大模型能力提升智能化水平，实现业务流程的自动化与智能决策。")
# print(words_list)