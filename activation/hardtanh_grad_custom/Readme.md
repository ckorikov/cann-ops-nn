# HardtanhGrad

##  产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Atlas A3 训练系列产品/Atlas A3 推理系列产品||
|Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件|√|

## 功能说明

- 算子功能：计算 Hardtanh 函数的梯度。

- 计算公式：
对于输入梯度 grad 和前向输入 x，HardtanhGrad 的计算公式为
$$
output = grad * (min_val <= x <= max_val ? 1 : 0)
$$

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>grad</td>
      <td>输入</td>
      <td>反向传播的梯度输入，公式中的grad。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>前向计算的输入值，公式中的x。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>output</td>
      <td>输出</td>
      <td>计算得到的梯度输出，公式中的output。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>min_val</td>
      <td>属性</td>
      <td>Hardtanh 函数的最小阈值，公式中的min_val。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>max_val</td>
      <td>属性</td>
      <td>Hardtanh 函数的最大阈值，公式中的max_val。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_hardtanh_grad](./examples/test_aclnn_hardtanh_grad.cpp) | 通过[aclnnHardtanhGrad](./docs/aclnnhardtanh_grad.md)接口方式调用HardtanhGrad算子。 |
| 图模式调用 | [test_geir_hardtanh_grad](./examples/test_geir_hardtanh_grad.cpp)   | 通过[算子IR](./op_graph/hardtanh_grad_proto.h)构图方式调用HardtanhGrad算子。 |