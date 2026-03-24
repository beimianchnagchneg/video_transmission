# FFT Verilog 示例

这个目录包含一个最小可用的 8 点基 2 FFT Verilog 实现及测试文件：

- `fft8_radix2.v`: 8 点 FFT（复数输入/输出，16 位有符号定点）
- `fft8_radix2_tb.v`: 对冲激输入进行功能验证的 testbench

## 运行仿真（需安装 iverilog）

```bash
cd hdl/fft
iverilog -g2012 -o fft8_sim fft8_radix2.v fft8_radix2_tb.v
vvp fft8_sim
```

若输出 `PASS`，说明当前测试通过。
