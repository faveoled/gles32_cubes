gcc -std=c11 main.c -o gles32_demo $(pkg-config --cflags --libs sdl2 glesv2) -lm 
