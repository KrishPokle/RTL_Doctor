// 4-bit shift register with an active-low asynchronous reset.
module shift_reg (
  input clk, input rst_n, input din,
  output reg [3:0] q
);
  always @(posedge clk or posedge rst_n) begin
    if (!rst_n) q <= 4'b0000;
    else q <= {q[2:0], din};
  end
endmodule
