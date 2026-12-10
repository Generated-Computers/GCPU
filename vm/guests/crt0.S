# rvvm guest start-up: the VM enters with a0 = hart index, a1 = input address, a2 = input
# length and sp set; RAM (including .bss) is zero. main's return value is the exit code.
    .section .text.start
    .globl _start
_start:
    call main
    li a7, 93
    ecall
