module fft8_radix2 (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               in_valid,
    input  wire signed [15:0] x0_re, x0_im,
    input  wire signed [15:0] x1_re, x1_im,
    input  wire signed [15:0] x2_re, x2_im,
    input  wire signed [15:0] x3_re, x3_im,
    input  wire signed [15:0] x4_re, x4_im,
    input  wire signed [15:0] x5_re, x5_im,
    input  wire signed [15:0] x6_re, x6_im,
    input  wire signed [15:0] x7_re, x7_im,
    output reg                out_valid,
    output reg signed [15:0]  y0_re, y0_im,
    output reg signed [15:0]  y1_re, y1_im,
    output reg signed [15:0]  y2_re, y2_im,
    output reg signed [15:0]  y3_re, y3_im,
    output reg signed [15:0]  y4_re, y4_im,
    output reg signed [15:0]  y5_re, y5_im,
    output reg signed [15:0]  y6_re, y6_im,
    output reg signed [15:0]  y7_re, y7_im
);

    localparam signed [15:0] W1_RE = 16'sd724;   // cos(pi/4) * 1024
    localparam signed [15:0] W1_IM = -16'sd724;  // -sin(pi/4) * 1024
    localparam signed [15:0] W2_RE = 16'sd0;     // cos(pi/2) * 1024
    localparam signed [15:0] W2_IM = -16'sd1024; // -sin(pi/2) * 1024
    localparam signed [15:0] W3_RE = -16'sd724;  // cos(3pi/4) * 1024
    localparam signed [15:0] W3_IM = -16'sd724;  // -sin(3pi/4) * 1024

    function automatic signed [15:0] mul_q10;
        input signed [15:0] a;
        input signed [15:0] b;
        reg signed [31:0] p;
        begin
            p = a * b;
            mul_q10 = p >>> 10;
        end
    endfunction

    function automatic signed [15:0] cmul_re;
        input signed [15:0] ar;
        input signed [15:0] ai;
        input signed [15:0] br;
        input signed [15:0] bi;
        begin
            cmul_re = mul_q10(ar, br) - mul_q10(ai, bi);
        end
    endfunction

    function automatic signed [15:0] cmul_im;
        input signed [15:0] ar;
        input signed [15:0] ai;
        input signed [15:0] br;
        input signed [15:0] bi;
        begin
            cmul_im = mul_q10(ar, bi) + mul_q10(ai, br);
        end
    endfunction

    reg signed [15:0] a0_re, a0_im, a1_re, a1_im, a2_re, a2_im, a3_re, a3_im;
    reg signed [15:0] a4_re, a4_im, a5_re, a5_im, a6_re, a6_im, a7_re, a7_im;
    reg signed [15:0] b0_re, b0_im, b1_re, b1_im, b2_re, b2_im, b3_re, b3_im;
    reg signed [15:0] b4_re, b4_im, b5_re, b5_im, b6_re, b6_im, b7_re, b7_im;
    reg signed [15:0] c0_re, c0_im, c1_re, c1_im, c2_re, c2_im, c3_re, c3_im;
    reg signed [15:0] c4_re, c4_im, c5_re, c5_im, c6_re, c6_im, c7_re, c7_im;
    reg signed [15:0] t23_re, t23_im, t45_re, t45_im, t67_re, t67_im;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            y0_re <= 0; y0_im <= 0; y1_re <= 0; y1_im <= 0;
            y2_re <= 0; y2_im <= 0; y3_re <= 0; y3_im <= 0;
            y4_re <= 0; y4_im <= 0; y5_re <= 0; y5_im <= 0;
            y6_re <= 0; y6_im <= 0; y7_re <= 0; y7_im <= 0;
        end else begin
            out_valid <= 1'b0;
            if (in_valid) begin
                // Minimal example: compute full 8-point FFT in one valid cycle.
                // stage 1
                a0_re = x0_re + x4_re; a0_im = x0_im + x4_im;
                a4_re = x0_re - x4_re; a4_im = x0_im - x4_im;
                a1_re = x1_re + x5_re; a1_im = x1_im + x5_im;
                a5_re = x1_re - x5_re; a5_im = x1_im - x5_im;
                a2_re = x2_re + x6_re; a2_im = x2_im + x6_im;
                a6_re = x2_re - x6_re; a6_im = x2_im - x6_im;
                a3_re = x3_re + x7_re; a3_im = x3_im + x7_im;
                a7_re = x3_re - x7_re; a7_im = x3_im - x7_im;

                // stage 2
                b0_re = a0_re + a2_re; b0_im = a0_im + a2_im;
                b2_re = a0_re - a2_re; b2_im = a0_im - a2_im;
                b1_re = a1_re + a3_re; b1_im = a1_im + a3_im;
                b3_re = a1_re - a3_re; b3_im = a1_im - a3_im;
                b4_re = a4_re + a6_re; b4_im = a4_im + a6_im;
                b6_re = a4_re - a6_re; b6_im = a4_im - a6_im;
                b5_re = a5_re + a7_re; b5_im = a5_im + a7_im;
                b7_re = a5_re - a7_re; b7_im = a5_im - a7_im;

                // stage 3 (twiddle multiply on odd indices)
                c0_re = b0_re + b1_re; c0_im = b0_im + b1_im;
                c4_re = b0_re - b1_re; c4_im = b0_im - b1_im;

                t23_re = cmul_re(b3_re, b3_im, W2_RE, W2_IM);
                t23_im = cmul_im(b3_re, b3_im, W2_RE, W2_IM);
                c2_re = b2_re + t23_re; c2_im = b2_im + t23_im;
                c6_re = b2_re - t23_re; c6_im = b2_im - t23_im;

                t45_re = cmul_re(b5_re, b5_im, W1_RE, W1_IM);
                t45_im = cmul_im(b5_re, b5_im, W1_RE, W1_IM);
                c1_re = b4_re + t45_re; c1_im = b4_im + t45_im;
                c5_re = b4_re - t45_re; c5_im = b4_im - t45_im;

                t67_re = cmul_re(b7_re, b7_im, W3_RE, W3_IM);
                t67_im = cmul_im(b7_re, b7_im, W3_RE, W3_IM);
                c3_re = b6_re + t67_re; c3_im = b6_im + t67_im;
                c7_re = b6_re - t67_re; c7_im = b6_im - t67_im;

                y0_re <= c0_re; y0_im <= c0_im;
                y1_re <= c1_re; y1_im <= c1_im;
                y2_re <= c2_re; y2_im <= c2_im;
                y3_re <= c3_re; y3_im <= c3_im;
                y4_re <= c4_re; y4_im <= c4_im;
                y5_re <= c5_re; y5_im <= c5_im;
                y6_re <= c6_re; y6_im <= c6_im;
                y7_re <= c7_re; y7_im <= c7_im;
                out_valid <= 1'b1;
            end
        end
    end
endmodule
