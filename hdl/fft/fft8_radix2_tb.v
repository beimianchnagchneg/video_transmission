`timescale 1ns/1ps

module fft8_radix2_tb;
  reg  signed [15:0] x0_re, x0_im;
  reg  signed [15:0] x1_re, x1_im;
  reg  signed [15:0] x2_re, x2_im;
  reg  signed [15:0] x3_re, x3_im;
  reg  signed [15:0] x4_re, x4_im;
  reg  signed [15:0] x5_re, x5_im;
  reg  signed [15:0] x6_re, x6_im;
  reg  signed [15:0] x7_re, x7_im;

  wire signed [23:0] y0_re, y0_im;
  wire signed [23:0] y1_re, y1_im;
  wire signed [23:0] y2_re, y2_im;
  wire signed [23:0] y3_re, y3_im;
  wire signed [23:0] y4_re, y4_im;
  wire signed [23:0] y5_re, y5_im;
  wire signed [23:0] y6_re, y6_im;
  wire signed [23:0] y7_re, y7_im;

  fft8_radix2 dut (
    .x0_re(x0_re), .x0_im(x0_im),
    .x1_re(x1_re), .x1_im(x1_im),
    .x2_re(x2_re), .x2_im(x2_im),
    .x3_re(x3_re), .x3_im(x3_im),
    .x4_re(x4_re), .x4_im(x4_im),
    .x5_re(x5_re), .x5_im(x5_im),
    .x6_re(x6_re), .x6_im(x6_im),
    .x7_re(x7_re), .x7_im(x7_im),
    .y0_re(y0_re), .y0_im(y0_im),
    .y1_re(y1_re), .y1_im(y1_im),
    .y2_re(y2_re), .y2_im(y2_im),
    .y3_re(y3_re), .y3_im(y3_im),
    .y4_re(y4_re), .y4_im(y4_im),
    .y5_re(y5_re), .y5_im(y5_im),
    .y6_re(y6_re), .y6_im(y6_im),
    .y7_re(y7_re), .y7_im(y7_im)
  );

  task clear_inputs;
    begin
      x0_re = 0; x0_im = 0;
      x1_re = 0; x1_im = 0;
      x2_re = 0; x2_im = 0;
      x3_re = 0; x3_im = 0;
      x4_re = 0; x4_im = 0;
      x5_re = 0; x5_im = 0;
      x6_re = 0; x6_im = 0;
      x7_re = 0; x7_im = 0;
    end
  endtask

  initial begin
    // Test 1: impulse at n=0 -> flat spectrum
    clear_inputs();
    x0_re = 16'sd1024;
    #1;
    if (!(y0_re == 1024 && y1_re == 1024 && y2_re == 1024 && y3_re == 1024 &&
          y4_re == 1024 && y5_re == 1024 && y6_re == 1024 && y7_re == 1024 &&
          y0_im == 0 && y1_im == 0 && y2_im == 0 && y3_im == 0 &&
          y4_im == 0 && y5_im == 0 && y6_im == 0 && y7_im == 0)) begin
      $display("Impulse outputs re: %0d %0d %0d %0d %0d %0d %0d %0d",
               y0_re, y1_re, y2_re, y3_re, y4_re, y5_re, y6_re, y7_re);
      $display("Impulse outputs im: %0d %0d %0d %0d %0d %0d %0d %0d",
               y0_im, y1_im, y2_im, y3_im, y4_im, y5_im, y6_im, y7_im);
      $fatal(1, "Impulse test failed");
    end

    // Test 2: constant real input -> DC only
    clear_inputs();
    x0_re = 16'sd256; x1_re = 16'sd256; x2_re = 16'sd256; x3_re = 16'sd256;
    x4_re = 16'sd256; x5_re = 16'sd256; x6_re = 16'sd256; x7_re = 16'sd256;
    #1;
    if (!(y0_re == 2048 && y0_im == 0 &&
          y1_re == 0 && y1_im == 0 &&
          y2_re == 0 && y2_im == 0 &&
          y3_re == 0 && y3_im == 0 &&
          y4_re == 0 && y4_im == 0 &&
          y5_re == 0 && y5_im == 0 &&
          y6_re == 0 && y6_im == 0 &&
          y7_re == 0 && y7_im == 0)) begin
      $display("DC outputs re: %0d %0d %0d %0d %0d %0d %0d %0d",
               y0_re, y1_re, y2_re, y3_re, y4_re, y5_re, y6_re, y7_re);
      $display("DC outputs im: %0d %0d %0d %0d %0d %0d %0d %0d",
               y0_im, y1_im, y2_im, y3_im, y4_im, y5_im, y6_im, y7_im);
      $fatal(1, "DC test failed");
    end

    $display("All fft8_radix2_tb tests passed.");
    $finish;
  end
endmodule
