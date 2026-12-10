.globl _start
_start:
    li t0, 0x12345
    li t1, 0
    li t4, 1000000
loop:
    slli t2, t0, 5
    sub t2, t2, t0
    add t0, t2, t1
    srli t3, t0, 7
    xor t0, t0, t3
    addi t1, t1, 1
    bne t1, t4, loop
    andi a0, t0, 255
    li a7, 93
    ecall
