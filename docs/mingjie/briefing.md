# Complete

# Update

## BCE vs Focal Loss：PCVR 里为什么要选 Focal Loss？

PCVR 是极不均衡的二分类，负样本可以是正样本的几十倍，所以才会有 Focal Loss 这种针对性设计

shell 里有个选项，可以选择 BCE loss or Focal Loss。 

Apr26 的第一次baseline只用了BCE。可以考虑明天的第二次baseline改成Focal Loss，看看效果。
