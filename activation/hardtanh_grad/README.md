# Hardtanh_grad

##  产品支持情况

| 产品 | 是否支持 |
| ---- | :----: |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |

## 功能说明

- 算子功能：激活函数aclnnHardtanh的反向。
- 计算公式：

  $$
  res_{i} = grad\_output_{i} \times grad\_self_{i}
  $$

  $$
  grad\_self_{i} = 
  \begin{cases}
    0,\ \ \ \ \ \ \ if \ \ self_{i}>max \\
    0,\ \ \ \ \ \ \  if\ \ self_{i}<min \\
    1,\ \ \ \ \ \ \ \ \ \ \ \ otherwise \\
  \end{cases}
  $$

$$out_i=value$$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1450px"><colgroup>
  <col style="width: 171px">
  <col style="width: 115px">
  <col style="width: 220px">
  <col style="width: 280px">
  <col style="width: 177px">
  <col style="width: 104px">
  <col style="width: 238px">
  <col style="width: 145px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
   <tbody>
      <tr>
      <td>grad</td>
      <td>输入</td>
      <td>反向传播过程中上一步输出的梯度，公式中的grad\_output。</td>
      <td><ul><li>不支持空Tensor。</li><li>grad、self和out的shape一致。</li><li>grad、self和out的数据类型一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>self</td>
      <td>输入</td>
      <td>正向的输入数据，公式中的self。</td>
      <td><ul><li>不支持空Tensor。</li><li>grad、self和out的shape一致。</li><li>gradt、self和out的数据类型一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
      <tr>
      <td>min_val</td>
      <td>输入</td>
      <td>线性范围的下限，公式中的min。</td>
      <td>-</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>-</td>
    </tr>
      <tr>
      <td>max_val</td>
      <td>输入</td>
      <td>线性范围的上限，公式中的max。</td>
      <td>-</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>-</td>
    </tr>
     <tr>
      <td>out</td>
      <td>输出</td>
      <td>计算得到梯度。</td>
      <td><ul><li>不支持空Tensor。</li><li>grad、self和out的shape一致。</li><li>grad、self和out的数据类型一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
      <tr>
      <td>workspaceSize</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>executor</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## 约束说明

gradOutput、self和out的shape和数据类型需要一致。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| -------------- |------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_geir_fills](./examples/test_geir_fills.cpp)   | 通过[算子IR](./op_graph/fills_proto.h)构图方式调用Fills算子。 |
