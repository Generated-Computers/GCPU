/* rvvm guest layout: everything from 0x1000 up; stack and input at the top of hart RAM. */
ENTRY(_start)
SECTIONS {
  . = 0x1000;
  .text : { *(.text.start) *(.text .text.*) }
  . = ALIGN(16);
  .rodata : { *(.rodata .rodata.* .srodata .srodata.*) }
  .data : { *(.data .data.* .sdata .sdata.*) }
  .bss : { *(.bss .bss.* .sbss .sbss.* COMMON) }
  _end = .;
  /DISCARD/ : { *(.comment) *(.riscv.attributes) *(.note*) }
}
