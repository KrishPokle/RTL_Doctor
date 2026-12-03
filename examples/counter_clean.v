// 8-bit counter with an enable and an active-low asynchronous reset.
module counter (
  input clk, input rst_n, input en,
  output reg [7:0] cnt
);
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) cnt <= 8'd0;
    else if (en) cnt <= cnt + 8'd1;
  end
endmodule
