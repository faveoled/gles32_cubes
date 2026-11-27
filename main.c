#define GL_GLEXT_PROTOTYPES

#include <SDL2/SDL.h>
#include <GLES3/gl32.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>

/* Number of 3D objects to draw (configurable via argv[1], default 64) */
#define K_DEFAULT_OBJECT_COUNT 64

/* Vertical phone screen size (portrait) */
#define K_SCREEN_WIDTH  720
#define K_SCREEN_HEIGHT 1280

/* GLSL ES 3.20 Vertex Shader (with model-view-projection) */
static const char* vertexShaderSource =
"#version 320 es\n"
"layout (location = 0) in vec3 aPos;\n"
"layout (location = 1) in vec3 aColor;\n"
"\n"
"uniform mat4 uMVP;\n"
"\n"
"out vec3 ourColor;\n"
"\n"
"void main() {\n"
"    gl_Position = uMVP * vec4(aPos, 1.0);\n"
"    ourColor = aColor;\n"
"}\n";

/* GLSL ES 3.20 Fragment Shader */
static const char* fragmentShaderSource =
"#version 320 es\n"
"precision mediump float;\n"
"\n"
"in vec3 ourColor;\n"
"out vec4 FragColor;\n"
"\n"
"void main() {\n"
"    FragColor = vec4(ourColor, 1.0);\n"
"}\n";

/* Text shader: single-color text rendered as quads */
static const char* textVertexShaderSource =
"#version 320 es\n"
"layout (location = 0) in vec2 aPos;\n"
"layout (location = 1) in vec2 aTexCoord;\n"
"\n"
"uniform mat4 uMVP;\n"
"\n"
"out vec2 vTexCoord;\n"
"\n"
"void main() {\n"
"    gl_Position = uMVP * vec4(aPos, 0.0, 1.0);\n"
"    vTexCoord = aTexCoord;\n"
"}\n";

static const char* textFragmentShaderSource =
"#version 320 es\n"
"precision mediump float;\n"
"\n"
"uniform sampler2D uTexture;\n"
"uniform vec4 uColor;\n"
"\n"
"in vec2 vTexCoord;\n"
"out vec4 FragColor;\n"
"\n"
"void main() {\n"
"    float alpha = texture(uTexture, vTexCoord).a;\n"
"    FragColor = vec4(uColor.rgb, uColor.a * alpha);\n"
"}\n";

static GLuint compileShader(GLenum type, const char* source) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, NULL);
    glCompileShader(shader);

    GLint success;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success) {
        char infoLog[512];
        glGetShaderInfoLog(shader, 512, NULL, infoLog);
        fprintf(stderr, "Shader compilation error:\n%s\n", infoLog);
    }
    return shader;
}

static GLuint linkProgram(GLuint program) {
    glLinkProgram(program);
    GLint success;
    glGetProgramiv(program, GL_LINK_STATUS, &success);
    if (!success) {
        char infoLog[512];
        glGetProgramInfoLog(program, 512, NULL, infoLog);
        fprintf(stderr, "Program linking error:\n%s\n", infoLog);
    }
    return program;
}

/* Minimal 4x4 matrix helpers (column-major, matching OpenGL) */
typedef struct { float m[16]; } Mat4;

static Mat4 mat4Identity(void) {
    Mat4 m;
    memset(&m, 0, sizeof(m));
    m.m[0]  = 1.0f; m.m[5]  = 1.0f;
    m.m[10] = 1.0f; m.m[15] = 1.0f;
    return m;
}

static Mat4 mat4Multiply(const Mat4* a, const Mat4* b) {
    Mat4 r;
    memset(&r, 0, sizeof(r));
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += a->m[k * 4 + row] * b->m[col * 4 + k];
            }
            r.m[col * 4 + row] = sum;
        }
    }
    return r;
}

static Mat4 mat4Perspective(float fovY, float aspect, float near, float far) {
    Mat4 m;
    memset(&m, 0, sizeof(m));
    float f = 1.0f / tanf(fovY * 0.5f);
    m.m[0]  = f / aspect;
    m.m[5]  = f;
    m.m[10] = (far + near) / (near - far);
    m.m[11] = -1.0f;
    m.m[14] = (2.0f * far * near) / (near - far);
    return m;
}

static Mat4 mat4Translate(float x, float y, float z) {
    Mat4 m = mat4Identity();
    m.m[12] = x;
    m.m[13] = y;
    m.m[14] = z;
    return m;
}

static Mat4 mat4RotateX(float angle) {
    Mat4 m = mat4Identity();
    float c = cosf(angle), s = sinf(angle);
    m.m[5]  = c; m.m[6] = -s;
    m.m[9]  = s; m.m[10] = c;
    return m;
}

static Mat4 mat4RotateY(float angle) {
    Mat4 m = mat4Identity();
    float c = cosf(angle), s = sinf(angle);
    m.m[0] = c; m.m[2] = s;
    m.m[8] = -s; m.m[10] = c;
    return m;
}

static Mat4 mat4Ortho(float left, float right, float bottom, float top,
                      float near, float far) {
    Mat4 m = mat4Identity();
    m.m[0]  = 2.0f / (right - left);
    m.m[5]  = 2.0f / (top - bottom);
    m.m[10] = -2.0f / (far - near);
    m.m[12] = -(right + left) / (right - left);
    m.m[13] = -(top + bottom) / (top - bottom);
    m.m[14] = -(far + near) / (far - near);
    return m;
}

/* Cube vertex data (position + color), 12 triangles = 36 vertices */
static float cubeVertices[] = {
    /* Front face */
    -0.5f, -0.5f,  0.5f,   1.0f, 0.0f, 0.0f,
     0.5f, -0.5f,  0.5f,   0.0f, 1.0f, 0.0f,
     0.5f,  0.5f,  0.5f,   0.0f, 0.0f, 1.0f,
     0.5f,  0.5f,  0.5f,   0.0f, 0.0f, 1.0f,
    -0.5f,  0.5f,  0.5f,   1.0f, 1.0f, 0.0f,
    -0.5f, -0.5f,  0.5f,   1.0f, 0.0f, 0.0f,
    /* Back face */
    -0.5f, -0.5f, -0.5f,   1.0f, 0.0f, 1.0f,
    -0.5f,  0.5f, -0.5f,   1.0f, 1.0f, 1.0f,
     0.5f,  0.5f, -0.5f,   0.0f, 1.0f, 1.0f,
     0.5f,  0.5f, -0.5f,   0.0f, 1.0f, 1.0f,
     0.5f, -0.5f, -0.5f,   0.0f, 0.0f, 1.0f,
    -0.5f, -0.5f, -0.5f,   1.0f, 0.0f, 1.0f,
    /* Left face */
    -0.5f, -0.5f,  0.5f,   0.0f, 1.0f, 0.0f,
    -0.5f, -0.5f, -0.5f,   1.0f, 0.0f, 1.0f,
    -0.5f,  0.5f, -0.5f,   1.0f, 1.0f, 1.0f,
    -0.5f,  0.5f, -0.5f,   1.0f, 1.0f, 1.0f,
    -0.5f,  0.5f,  0.5f,   0.0f, 0.0f, 1.0f,
    -0.5f, -0.5f,  0.5f,   0.0f, 1.0f, 0.0f,
    /* Right face */
     0.5f, -0.5f, -0.5f,   1.0f, 0.0f, 0.0f,
     0.5f,  0.5f, -0.5f,   0.0f, 1.0f, 0.0f,
     0.5f,  0.5f,  0.5f,   0.0f, 0.0f, 1.0f,
     0.5f,  0.5f,  0.5f,   0.0f, 0.0f, 1.0f,
     0.5f, -0.5f,  0.5f,   1.0f, 1.0f, 0.0f,
     0.5f, -0.5f, -0.5f,   1.0f, 0.0f, 0.0f,
    /* Top face */
    -0.5f,  0.5f,  0.5f,   0.0f, 1.0f, 1.0f,
     0.5f,  0.5f,  0.5f,   1.0f, 1.0f, 0.0f,
     0.5f,  0.5f, -0.5f,   1.0f, 0.0f, 1.0f,
     0.5f,  0.5f, -0.5f,   1.0f, 0.0f, 1.0f,
    -0.5f,  0.5f, -0.5f,   0.0f, 0.0f, 1.0f,
    -0.5f,  0.5f,  0.5f,   0.0f, 1.0f, 1.0f,
    /* Bottom face */
    -0.5f, -0.5f, -0.5f,   1.0f, 0.0f, 1.0f,
     0.5f, -0.5f, -0.5f,   0.0f, 0.0f, 1.0f,
     0.5f, -0.5f,  0.5f,   0.0f, 1.0f, 0.0f,
     0.5f, -0.5f,  0.5f,   0.0f, 1.0f, 0.0f,
    -0.5f, -0.5f,  0.5f,   1.0f, 1.0f, 0.0f,
    -0.5f, -0.5f, -0.5f,   1.0f, 0.0f, 1.0f,
};

/* 5x7 bitmap font glyph data for "0123456789.FPS: " (index 0-11) */
/* Index: 0-9 digits, 10='.', 11=' ' */
static const unsigned char fontGlyphs[12][7] = {
    {0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110}, /* 0 */
    {0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110}, /* 1 */
    {0b01110, 0b00001, 0b00001, 0b01110, 0b10000, 0b10000, 0b11111}, /* 2 */
    {0b01110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b01110}, /* 3 */
    {0b10001, 0b10001, 0b10001, 0b11111, 0b00001, 0b00001, 0b00001}, /* 4 */
    {0b11111, 0b10000, 0b10000, 0b11110, 0b00001, 0b00001, 0b01110}, /* 5 */
    {0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110}, /* 6 */
    {0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000}, /* 7 */
    {0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110}, /* 8 */
    {0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b10001, 0b01110}, /* 9 */
    {0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100}, /* . */
    {0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000}, /* space */
};

static int charIndex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c == '.') return 10;
    return 11; /* space / unknown */
}

/* Build an alpha texture atlas from the 5x7 font */
static GLuint buildFontAtlas(void) {
    const int cellW = 6, cellH = 8;
    const int cols = 4, rows = 3;
    const int atlasW = cols * cellW;
    const int atlasH = rows * cellH;

    unsigned char* pixels = calloc((size_t)atlasW * atlasH, 1);

    for (int g = 0; g < 12; ++g) {
        int col = g % cols;
        int row = g / cols;
        int baseX = col * cellW;
        int baseY = row * cellH;
        for (int r = 0; r < 7; ++r) {
            unsigned char bits = fontGlyphs[g][r];
            for (int c = 0; c < 5; ++c) {
                if (bits & (1u << (4 - c))) {
                    int px = baseX + c;
                    int py = baseY + r;
                    pixels[(size_t)py * atlasW + px] = 255;
                }
            }
        }
    }

    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_ALPHA, atlasW, atlasH, 0,
                 GL_ALPHA, GL_UNSIGNED_BYTE, pixels);

    free(pixels);
    return tex;
}

typedef struct {
    Mat4 model;
    float color[3];
    float rotX, rotY;
} ObjectInstance;

static float fastrandf(unsigned int* seed, float min, float max) {
    *seed = (*seed * 1103515245u + 12345u) & 0x7fffffffu;
    float t = (float)*seed / (float)0x7fffffffu;
    return min + t * (max - min);
}

int main(int argc, char* argv[]) {
    int objectCount = K_DEFAULT_OBJECT_COUNT;
    if (argc > 1) {
        objectCount = atoi(argv[1]);
        if (objectCount < 1) objectCount = 1;
    }

    if (SDL_Init(SDL_INIT_VIDEO) < 0) {
        fprintf(stderr, "SDL init failed: %s\n", SDL_GetError());
        return -1;
    }

    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_ES);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 2);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);

    SDL_Window* window = SDL_CreateWindow(
        "GLES 3.2 Performance Test",
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        K_SCREEN_WIDTH, K_SCREEN_HEIGHT,
        SDL_WINDOW_OPENGL | SDL_WINDOW_SHOWN | SDL_WINDOW_RESIZABLE
    );

    if (!window) {
        fprintf(stderr, "Window creation failed: %s\n", SDL_GetError());
        SDL_Quit();
        return -1;
    }

    SDL_GLContext glContext = SDL_GL_CreateContext(window);
    if (!glContext) {
        fprintf(stderr, "GLES 3.2 context creation failed: %s\n", SDL_GetError());
        SDL_DestroyWindow(window);
        SDL_Quit();
        return -1;
    }

    SDL_GL_SetSwapInterval(0); /* no vsync for accurate FPS */

    printf("GL Version: %s\n", glGetString(GL_VERSION));
    printf("Rendering %d objects\n", objectCount);

    /* Main shader program */
    GLuint vertexShader = compileShader(GL_VERTEX_SHADER, vertexShaderSource);
    GLuint fragmentShader = compileShader(GL_FRAGMENT_SHADER, fragmentShaderSource);
    GLuint shaderProgram = glCreateProgram();
    glAttachShader(shaderProgram, vertexShader);
    glAttachShader(shaderProgram, fragmentShader);
    linkProgram(shaderProgram);
    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);
    GLint mvpLoc = glGetUniformLocation(shaderProgram, "uMVP");

    /* Text shader program */
    GLuint textVS = compileShader(GL_VERTEX_SHADER, textVertexShaderSource);
    GLuint textFS = compileShader(GL_FRAGMENT_SHADER, textFragmentShaderSource);
    GLuint textProgram = glCreateProgram();
    glAttachShader(textProgram, textVS);
    glAttachShader(textProgram, textFS);
    linkProgram(textProgram);
    glDeleteShader(textVS);
    glDeleteShader(textFS);
    GLint textMVPLoc = glGetUniformLocation(textProgram, "uMVP");
    GLint textTexLoc = glGetUniformLocation(textProgram, "uTexture");
    GLint textColorLoc = glGetUniformLocation(textProgram, "uColor");

    /* Cube VAO/VBO */
    GLuint cubeVAO, cubeVBO;
    glGenVertexArrays(1, &cubeVAO);
    glGenBuffers(1, &cubeVBO);
    glBindVertexArray(cubeVAO);
    glBindBuffer(GL_ARRAY_BUFFER, cubeVBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(cubeVertices), cubeVertices, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (const void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float),
                          (const void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    glBindVertexArray(0);

    /* Text quad VAO/VBO */
    GLuint textVAO, textVBO;
    glGenVertexArrays(1, &textVAO);
    glGenBuffers(1, &textVBO);
    glBindVertexArray(textVAO);
    glBindBuffer(GL_ARRAY_BUFFER, textVBO);
    glBufferData(GL_ARRAY_BUFFER, 4 * 4 * sizeof(float) * 1024, NULL, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (const void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float),
                          (const void*)(2 * sizeof(float)));
    glEnableVertexAttribArray(1);
    glBindVertexArray(0);

    /* Font atlas texture */
    GLuint fontTex = buildFontAtlas();

    /* Generate object instances */
    unsigned int seed = 12345u;
    ObjectInstance* objects = malloc((size_t)objectCount * sizeof(ObjectInstance));
    for (int i = 0; i < objectCount; ++i) {
        objects[i].model = mat4Translate(
            fastrandf(&seed, -3.0f, 3.0f),
            fastrandf(&seed, -3.0f, 3.0f),
            -6.0f);
        objects[i].color[0] = fastrandf(&seed, 0.0f, 1.0f);
        objects[i].color[1] = fastrandf(&seed, 0.0f, 1.0f);
        objects[i].color[2] = fastrandf(&seed, 0.0f, 1.0f);
        objects[i].rotX = fastrandf(&seed, 0.0f, 6.2831853f);
        objects[i].rotY = fastrandf(&seed, 0.0f, 6.2831853f);
    }

    /* FPS tracking */
    Uint64 frameStart = SDL_GetPerformanceCounter();
    int frameCount = 0;
    float fps = 0.0f;
    char fpsText[32] = "FPS: 0.0";

    bool running = true;
    SDL_Event event;
    float angle = 0.0f;

    while (running) {
        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_QUIT) {
                running = false;
            } else if (event.type == SDL_KEYDOWN) {
                if (event.key.keysym.sym == SDLK_ESCAPE) {
                    running = false;
                }
            }
        }

        angle += 0.01f;

        int w = K_SCREEN_WIDTH, h = K_SCREEN_HEIGHT;
        SDL_GetWindowSize(window, &w, &h);
        if (w == 0 || h == 0) continue;
        glViewport(0, 0, w, h);

        glClearColor(0.10f, 0.10f, 0.12f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glEnable(GL_DEPTH_TEST);

        /* Draw 3D objects */
        glUseProgram(shaderProgram);
        glBindVertexArray(cubeVAO);

        Mat4 proj = mat4Perspective(1.047f, (float)w / (float)h, 0.1f, 100.0f);
        Mat4 view = mat4Identity();

        for (int i = 0; i < objectCount; ++i) {
            Mat4 rotX = mat4RotateX(angle + objects[i].rotX);
            Mat4 rotY = mat4RotateY(angle * 0.5f + objects[i].rotY);
            Mat4 rot = mat4Multiply(&rotX, &rotY);
            Mat4 model = mat4Multiply(&objects[i].model, &rot);
            Mat4 mvp = mat4Multiply(&proj, &model);
            mvp = mat4Multiply(&mvp, &view);
            glUniformMatrix4fv(mvpLoc, 1, GL_FALSE, mvp.m);
            glDrawArrays(GL_TRIANGLES, 0, 36);
        }

        /* Draw FPS overlay */
        {
            ++frameCount;
            Uint64 now = SDL_GetPerformanceCounter();
            Uint64 freq = SDL_GetPerformanceFrequency();
            double elapsed = (double)(now - frameStart) / (double)freq;
            if (elapsed >= 1.0) {
                fps = (float)((double)frameCount / elapsed);
                frameStart = now;
                frameCount = 0;
                snprintf(fpsText, sizeof(fpsText), "FPS: %.1f", fps);
            }

            /* Build quad vertices for the FPS text */
            const int charW = 6, charH = 8, spacing = 2;
            const char* text = fpsText;
            int textLen = 0;
            while (text[textLen]) ++textLen;

            float* verts = malloc((size_t)textLen * 4 * 4 * sizeof(float));
            int vcount = 0;
            float x = 10.0f, y = (float)h - 30.0f;

            for (int i = 0; i < textLen; ++i) {
                int gi = charIndex(text[i]);
                float u0 = (float)((gi % 4) * 6) / 24.0f;
                float v0 = (float)((gi / 4) * 8) / 24.0f;
                float u1 = u0 + (float)charW / 24.0f;
                float v1 = v0 + (float)charH / 24.0f;

                /* Ortho: screen y=0 is top. Glyph spans y (top) to y+charH (bottom).
                   Texture row 0 (v0) is top of glyph, row 6 (v1) is bottom. */

                /* top-left */
                verts[vcount++] = x;           verts[vcount++] = y;
                verts[vcount++] = u0;          verts[vcount++] = v0;
                /* bottom-left */
                verts[vcount++] = x;           verts[vcount++] = y + charH;
                verts[vcount++] = u0;          verts[vcount++] = v1;
                /* top-right */
                verts[vcount++] = x + charW;   verts[vcount++] = y;
                verts[vcount++] = u1;          verts[vcount++] = v0;
                /* bottom-right */
                verts[vcount++] = x + charW;   verts[vcount++] = y + charH;
                verts[vcount++] = u1;          verts[vcount++] = v1;

                x += (float)(charW + spacing);
            }

            glDisable(GL_DEPTH_TEST);
            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

            glUseProgram(textProgram);
            glBindVertexArray(textVAO);
            glBindBuffer(GL_ARRAY_BUFFER, textVBO);
            glBufferData(GL_ARRAY_BUFFER, vcount * sizeof(float), verts, GL_DYNAMIC_DRAW);

            Mat4 ortho = mat4Ortho(0.0f, (float)w, (float)h, 0.0f, -1.0f, 1.0f);
            glUniformMatrix4fv(textMVPLoc, 1, GL_FALSE, ortho.m);
            glUniform1i(textTexLoc, 0);
            glUniform4f(textColorLoc, 1.0f, 0.0f, 0.0f, 1.0f); /* red text */
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, fontTex);

            /* Each glyph is an independent 4-vertex triangle strip */
            for (int g = 0; g < textLen; ++g) {
                glDrawArrays(GL_TRIANGLE_STRIP, g * 4, 4);
            }

            glDisable(GL_BLEND);
            glEnable(GL_DEPTH_TEST);

            free(verts);
        }

        SDL_GL_SwapWindow(window);

        /* Console FPS update once per second */
        static Uint64 lastConsole = 0;
        Uint64 now = SDL_GetPerformanceCounter();
        if ((now - lastConsole) * 1000 / SDL_GetPerformanceFrequency() >= 1000) {
            printf("\r%s   ", fpsText);
            fflush(stdout);
            lastConsole = now;
        }
    }

    printf("\n");

    free(objects);
    glDeleteVertexArrays(1, &cubeVAO);
    glDeleteBuffers(1, &cubeVBO);
    glDeleteVertexArrays(1, &textVAO);
    glDeleteBuffers(1, &textVBO);
    glDeleteTextures(1, &fontTex);
    glDeleteProgram(shaderProgram);
    glDeleteProgram(textProgram);

    SDL_GL_DeleteContext(glContext);
    SDL_DestroyWindow(window);
    SDL_Quit();

    return 0;
}
