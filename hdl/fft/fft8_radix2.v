`timescale 1ns/1ps

module fft8_radix2 #(
  parameter integer IN_WIDTH = 16,
  parameter integer OUT_WIDTH = 24
) (
  input  signed [IN_WIDTH-1:0] x0_re,
  input  signed [IN_WIDTH-1:0] x0_im,
  input  signed [IN_WIDTH-1:0] x1_re,
  input  signed [IN_WIDTH-1:0] x1_im,
  input  signed [IN_WIDTH-1:0] x2_re,
  input  signed [IN_WIDTH-1:0] x2_im,
  input  signed [IN_WIDTH-1:0] x3_re,
  input  signed [IN_WIDTH-1:0] x3_im,
  input  signed [IN_WIDTH-1:0] x4_re,
  input  signed [IN_WIDTH-1:0] x4_im,
  input  signed [IN_WIDTH-1:0] x5_re,
  input  signed [IN_WIDTH-1:0] x5_im,
  input  signed [IN_WIDTH-1:0] x6_re,
  input  signed [IN_WIDTH-1:0] x6_im,
  input  signed [IN_WIDTH-1:0] x7_re,
  input  signed [IN_WIDTH-1:0] x7_im,

  output signed [OUT_WIDTH-1:0] y0_re,
  output signed [OUT_WIDTH-1:0] y0_im,
  output signed [OUT_WIDTH-1:0] y1_re,
  output signed [OUT_WIDTH-1:0] y1_im,
  output signed [OUT_WIDTH-1:0] y2_re,
  output signed [OUT_WIDTH-1:0] y2_im,
  output signed [OUT_WIDTH-1:0] y3_re,
  output signed [OUT_WIDTH-1:0] y3_im,
  output signed [OUT_WIDTH-1:0] y4_re,
  output signed [OUT_WIDTH-1:0] y4_im,
  output signed [OUT_WIDTH-1:0] y5_re,
  output signed [OUT_WIDTH-1:0] y5_im,
  output signed [OUT_WIDTH-1:0] y6_re,
  output signed [OUT_WIDTH-1:0] y6_im,
  output signed [OUT_WIDTH-1:0] y7_re,
  output signed [OUT_WIDTH-1:0] y7_im
);
  // Q1.15 twiddle constant, where 32768 = 2^15 is the Q1.15 scaling factor:
  // cos(pi/4) = sin(pi/4) ~= 0.70710678 => round(0.70710678 * 2^15) = 23170
  localparam signed [15:0] COS_PI_4 = 16'sd23170;

  // 4-point FFT helper width
  localparam integer W = IN_WIDTH + 3;

  function automatic signed [W:0] q15_mul;
    input signed [W:0] a;
    input signed [15:0] b;
    // Signed product width = width(a) + width(b) = (W+1) + 16 = W+17 bits.
    reg signed [W+16:0] p;
    begin
      p = $signed(a) * $signed(b);
      q15_mul = p >>> 15;
    end
  endfunction

  // Even-indexed 4-point FFT inputs: x0, x2, x4, x6
  wire signed [W-1:0] e_b0_re = $signed(x0_re) + $signed(x4_re);
  wire signed [W-1:0] e_b0_im = $signed(x0_im) + $signed(x4_im);
  wire signed [W-1:0] e_b1_re = $signed(x0_re) - $signed(x4_re);
  wire signed [W-1:0] e_b1_im = $signed(x0_im) - $signed(x4_im);
  wire signed [W-1:0] e_b2_re = $signed(x2_re) + $signed(x6_re);
  wire signed [W-1:0] e_b2_im = $signed(x2_im) + $signed(x6_im);
  wire signed [W-1:0] e_b3_re = $signed(x2_re) - $signed(x6_re);
  wire signed [W-1:0] e_b3_im = $signed(x2_im) - $signed(x6_im);

  wire signed [W:0] e0_re = e_b0_re + e_b2_re;
  wire signed [W:0] e0_im = e_b0_im + e_b2_im;
  wire signed [W:0] e2_re = e_b0_re - e_b2_re;
  wire signed [W:0] e2_im = e_b0_im - e_b2_im;
  wire signed [W:0] e1_re = e_b1_re + e_b3_im; // b1 - j*b3
  wire signed [W:0] e1_im = e_b1_im - e_b3_re;
  wire signed [W:0] e3_re = e_b1_re - e_b3_im; // b1 + j*b3
  wire signed [W:0] e3_im = e_b1_im + e_b3_re;

  // Odd-indexed 4-point FFT inputs: x1, x3, x5, x7
  wire signed [W-1:0] o_b0_re = $signed(x1_re) + $signed(x5_re);
  wire signed [W-1:0] o_b0_im = $signed(x1_im) + $signed(x5_im);
  wire signed [W-1:0] o_b1_re = $signed(x1_re) - $signed(x5_re);
  wire signed [W-1:0] o_b1_im = $signed(x1_im) - $signed(x5_im);
  wire signed [W-1:0] o_b2_re = $signed(x3_re) + $signed(x7_re);
  wire signed [W-1:0] o_b2_im = $signed(x3_im) + $signed(x7_im);
  wire signed [W-1:0] o_b3_re = $signed(x3_re) - $signed(x7_re);
  wire signed [W-1:0] o_b3_im = $signed(x3_im) - $signed(x7_im);

  wire signed [W:0] o0_re = o_b0_re + o_b2_re;
  wire signed [W:0] o0_im = o_b0_im + o_b2_im;
  wire signed [W:0] o2_re = o_b0_re - o_b2_re;
  wire signed [W:0] o2_im = o_b0_im - o_b2_im;
  wire signed [W:0] o1_re = o_b1_re + o_b3_im; // b1 - j*b3
  wire signed [W:0] o1_im = o_b1_im - o_b3_re;
  wire signed [W:0] o3_re = o_b1_re - o_b3_im; // b1 + j*b3
  wire signed [W:0] o3_im = o_b1_im + o_b3_re;

  // Twiddle multiplication for odd branch before final combine
  // W8^0 = 1 + j0
  wire signed [W:0] tw0_re = o0_re;
  wire signed [W:0] tw0_im = o0_im;

  // W8^1 = cos(pi/4) - j*sin(pi/4)
  wire signed [W:0] tw1_re = q15_mul(o1_re, COS_PI_4) + q15_mul(o1_im, COS_PI_4);
  wire signed [W:0] tw1_im = q15_mul(o1_im, COS_PI_4) - q15_mul(o1_re, COS_PI_4);

  // W8^2 = 0 - j1
  wire signed [W:0] tw2_re = o2_im;
  wire signed [W:0] tw2_im = -o2_re;

  // W8^3 = -cos(pi/4) - j*sin(pi/4)
  wire signed [W:0] tw3_re = -q15_mul(o3_re, COS_PI_4) + q15_mul(o3_im, COS_PI_4);
  wire signed [W:0] tw3_im = -q15_mul(o3_re, COS_PI_4) - q15_mul(o3_im, COS_PI_4);

  // Final combine
  assign y0_re = e0_re + tw0_re;
  assign y0_im = e0_im + tw0_im;
  assign y4_re = e0_re - tw0_re;
  assign y4_im = e0_im - tw0_im;

  assign y1_re = e1_re + tw1_re;
  assign y1_im = e1_im + tw1_im;
  assign y5_re = e1_re - tw1_re;
  assign y5_im = e1_im - tw1_im;

  assign y2_re = e2_re + tw2_re;
  assign y2_im = e2_im + tw2_im;
  assign y6_re = e2_re - tw2_re;
  assign y6_im = e2_im - tw2_im;

  assign y3_re = e3_re + tw3_re;
  assign y3_im = e3_im + tw3_im;
  assign y7_re = e3_re - tw3_re;
  assign y7_im = e3_im - tw3_im;

endmodule
