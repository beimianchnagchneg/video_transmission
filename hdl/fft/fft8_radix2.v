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

    reg signed [15:0] a0r, a0i, a1r, a1i, a2r, a2i, a3r, a3i, a4r, a4i, a5r, a5i, a6r, a6i, a7r, a7i;
    reg signed [15:0] b0r, b0i, b1r, b1i, b2r, b2i, b3r, b3i, b4r, b4i, b5r, b5i, b6r, b6i, b7r, b7i;
    reg signed [15:0] c0r, c0i, c1r, c1i, c2r, c2i, c3r, c3i, c4r, c4i, c5r, c5i, c6r, c6i, c7r, c7i;
    reg signed [15:0] t_re, t_im;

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
                // stage 1
                a0r = x0_re + x4_re; a0i = x0_im + x4_im;
                a4r = x0_re - x4_re; a4i = x0_im - x4_im;
                a1r = x1_re + x5_re; a1i = x1_im + x5_im;
                a5r = x1_re - x5_re; a5i = x1_im - x5_im;
                a2r = x2_re + x6_re; a2i = x2_im + x6_im;
                a6r = x2_re - x6_re; a6i = x2_im - x6_im;
                a3r = x3_re + x7_re; a3i = x3_im + x7_im;
                a7r = x3_re - x7_re; a7i = x3_im - x7_im;

                // stage 2
                b0r = a0r + a2r; b0i = a0i + a2i;
                b2r = a0r - a2r; b2i = a0i - a2i;
                b1r = a1r + a3r; b1i = a1i + a3i;
                b3r = a1r - a3r; b3i = a1i - a3i;
                b4r = a4r + a6r; b4i = a4i + a6i;
                b6r = a4r - a6r; b6i = a4i - a6i;
                b5r = a5r + a7r; b5i = a5i + a7i;
                b7r = a5r - a7r; b7i = a5i - a7i;

                // stage 3 (twiddle multiply on odd indices)
                c0r = b0r + b1r; c0i = b0i + b1i;
                c4r = b0r - b1r; c4i = b0i - b1i;

                t_re = cmul_re(b3r, b3i, W2_RE, W2_IM);
                t_im = cmul_im(b3r, b3i, W2_RE, W2_IM);
                c2r = b2r + t_re; c2i = b2i + t_im;
                c6r = b2r - t_re; c6i = b2i - t_im;

                t_re = cmul_re(b5r, b5i, W1_RE, W1_IM);
                t_im = cmul_im(b5r, b5i, W1_RE, W1_IM);
                c1r = b4r + t_re; c1i = b4i + t_im;
                c5r = b4r - t_re; c5i = b4i - t_im;

                t_re = cmul_re(b7r, b7i, W3_RE, W3_IM);
                t_im = cmul_im(b7r, b7i, W3_RE, W3_IM);
                c3r = b6r + t_re; c3i = b6i + t_im;
                c7r = b6r - t_re; c7i = b6i - t_im;

                y0_re <= c0r; y0_im <= c0i;
                y1_re <= c1r; y1_im <= c1i;
                y2_re <= c2r; y2_im <= c2i;
                y3_re <= c3r; y3_im <= c3i;
                y4_re <= c4r; y4_im <= c4i;
                y5_re <= c5r; y5_im <= c5i;
                y6_re <= c6r; y6_im <= c6i;
                y7_re <= c7r; y7_im <= c7i;
                out_valid <= 1'b1;
            end
        end
    end
endmodule
