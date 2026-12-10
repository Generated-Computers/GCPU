param([string]$File)
& signtool sign /a /fd SHA256 $File
