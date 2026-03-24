`timescale 1ns/1ps

module fft8_radix2_tb;
    reg clk = 1'b0;
    reg rst_n = 1'b0;
    reg in_valid = 1'b0;
    reg signed [15:0] x0_re, x0_im, x1_re, x1_im, x2_re, x2_im, x3_re, x3_im;
    reg signed [15:0] x4_re, x4_im, x5_re, x5_im, x6_re, x6_im, x7_re, x7_im;
    wire out_valid;
    wire signed [15:0] y0_re, y0_im, y1_re, y1_im, y2_re, y2_im, y3_re, y3_im;
    wire signed [15:0] y4_re, y4_im, y5_re, y5_im, y6_re, y6_im, y7_re, y7_im;

    fft8_radix2 dut (
        .clk(clk), .rst_n(rst_n), .in_valid(in_valid),
        .x0_re(x0_re), .x0_im(x0_im), .x1_re(x1_re), .x1_im(x1_im),
        .x2_re(x2_re), .x2_im(x2_im), .x3_re(x3_re), .x3_im(x3_im),
        .x4_re(x4_re), .x4_im(x4_im), .x5_re(x5_re), .x5_im(x5_im),
        .x6_re(x6_re), .x6_im(x6_im), .x7_re(x7_re), .x7_im(x7_im),
        .out_valid(out_valid),
        .y0_re(y0_re), .y0_im(y0_im), .y1_re(y1_re), .y1_im(y1_im),
        .y2_re(y2_re), .y2_im(y2_im), .y3_re(y3_re), .y3_im(y3_im),
        .y4_re(y4_re), .y4_im(y4_im), .y5_re(y5_re), .y5_im(y5_im),
        .y6_re(y6_re), .y6_im(y6_im), .y7_re(y7_re), .y7_im(y7_im)
    );

    always #5 clk = ~clk;

    initial begin
        x0_re = 0; x0_im = 0; x1_re = 0; x1_im = 0; x2_re = 0; x2_im = 0; x3_re = 0; x3_im = 0;
        x4_re = 0; x4_im = 0; x5_re = 0; x5_im = 0; x6_re = 0; x6_im = 0; x7_re = 0; x7_im = 0;

        #20 rst_n = 1'b1;
        @(posedge clk);
        in_valid <= 1'b1;
        // impulse input: FFT should be all ones (real)
        x0_re <= 16'sd1; x0_im <= 16'sd0;
        x1_re <= 16'sd0; x1_im <= 16'sd0;
        x2_re <= 16'sd0; x2_im <= 16'sd0;
        x3_re <= 16'sd0; x3_im <= 16'sd0;
        x4_re <= 16'sd0; x4_im <= 16'sd0;
        x5_re <= 16'sd0; x5_im <= 16'sd0;
        x6_re <= 16'sd0; x6_im <= 16'sd0;
        x7_re <= 16'sd0; x7_im <= 16'sd0;
        @(posedge clk);
        in_valid <= 1'b0;

        wait(out_valid);
        $display("FFT out:");
        $display("Y0=(%0d,%0d) Y1=(%0d,%0d) Y2=(%0d,%0d) Y3=(%0d,%0d)", y0_re,y0_im,y1_re,y1_im,y2_re,y2_im,y3_re,y3_im);
        $display("Y4=(%0d,%0d) Y5=(%0d,%0d) Y6=(%0d,%0d) Y7=(%0d,%0d)", y4_re,y4_im,y5_re,y5_im,y6_re,y6_im,y7_re,y7_im);

        if (y0_re!==16'sd1 || y1_re!==16'sd1 || y2_re!==16'sd1 || y3_re!==16'sd1 ||
            y4_re!==16'sd1 || y5_re!==16'sd1 || y6_re!==16'sd1 || y7_re!==16'sd1) begin
            $fatal(1, "unexpected FFT real outputs for impulse");
        end
        if (y0_im!==16'sd0 || y1_im!==16'sd0 || y2_im!==16'sd0 || y3_im!==16'sd0 ||
            y4_im!==16'sd0 || y5_im!==16'sd0 || y6_im!==16'sd0 || y7_im!==16'sd0) begin
            $fatal(1, "unexpected FFT imag outputs for impulse");
        end

        $display("PASS");
        #10 $finish;
    end
endmodule
