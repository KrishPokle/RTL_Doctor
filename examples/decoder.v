// 2-to-4 decoder with an enable.
module decoder (
  input en, input [1:0] sel,
  output reg [3:0] y
);
  always @(*) begin
    if (en) begin
      case (sel)
        2'b00: y = 4'b0001;
        2'b01: y = 4'b0010;
        2'b10: y = 4'b0100;
      endcase
    end else begin
      y = 4'b0000;
    end
  end
endmodule
