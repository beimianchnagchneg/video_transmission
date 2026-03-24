# FFT Verilog Module

本目录提供一个最小可用的 8 点 Radix-2 FFT Verilog 实现。

## 文件

- `fft8_radix2.v`：8 点复数 FFT（组合逻辑，定点）
- `fft8_radix2_tb.v`：基础测试台（冲激输入、直流输入）

## 运行测试

```bash
iverilog -g2012 -o /tmp/fft8_tb.out hdl/fft/fft8_radix2.v hdl/fft/fft8_radix2_tb.v
vvp /tmp/fft8_tb.out
```

输出 `All fft8_radix2_tb tests passed.` 表示测试通过。
