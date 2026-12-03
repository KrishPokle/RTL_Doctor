// Half adder: the sum and the carry of two bits.
module half_adder (
  input a, input b,
  output sum, output carry
);
  assign sum = a ^ b;
  assign carry = a | b;
endmodule
