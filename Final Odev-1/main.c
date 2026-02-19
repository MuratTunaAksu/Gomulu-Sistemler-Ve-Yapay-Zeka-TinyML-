#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

// 1. Adým: Desteklenen Veri Tiplerini Tanýmlama
typedef enum {
    TYPE_FLOAT32,
    TYPE_FLOAT16, 
    TYPE_INT8
} DataType;

// 2. Adým: UNION Kullanýmý
typedef union {
    float* f32_data;
    uint16_t* f16_data;
    int8_t* i8_data;
} TensorData;

// 3. Adým: TENSÖR Yapýsý (Struct)
typedef struct {
    int rows;
    int cols;
    DataType type;
    TensorData data;    
    
    float scale;
    int8_t zero_point;
} Tensor;

// Tensör oluþturma fonksiyonu
Tensor create_tensor(int rows, int cols, DataType type) {
    Tensor t;
    t.rows = rows;
    t.cols = cols;
    t.type = type;
    t.scale = 1.0f;
    t.zero_point = 0;
    
    int size = rows * cols;
    
    if (type == TYPE_FLOAT32) {
        t.data.f32_data = (float*)malloc(size * sizeof(float));
    } else if (type == TYPE_INT8) {
        t.data.i8_data = (int8_t*)malloc(size * sizeof(int8_t));
    }
    
    return t;
}

// Tensör belleðini serbest býrakma
void free_tensor(Tensor* t) {
    if (t->type == TYPE_FLOAT32) free(t->data.f32_data);
    else if (t->type == TYPE_INT8) free(t->data.i8_data);
}

// Quantization Ýþlemi: FLOAT32 -> INT8 (Asimetrik Nicemleme)
void quantize_tensor(Tensor* f32_t, Tensor* i8_t) {
    int size = f32_t->rows * f32_t->cols;
    int i; // HATA ÇÖZÜMÜ: Deðiþkeni döngü dýþýnda tanýmlýyoruz
    
    // 1. Min ve Max deðerleri bul
    float min_val = f32_t->data.f32_data[0];
    float max_val = f32_t->data.f32_data[0];
    
    for(i = 1; i < size; i++) { // 'int i' yerine sadece 'i' kullanýyoruz
        if(f32_t->data.f32_data[i] < min_val) min_val = f32_t->data.f32_data[i];
        if(f32_t->data.f32_data[i] > max_val) max_val = f32_t->data.f32_data[i];
    }
    
    // 2. Scale ve Zero Point hesapla
    i8_t->scale = (max_val - min_val) / 255.0f;
    
    if (i8_t->scale == 0) i8_t->scale = 1.0f; 
    
    int z_point = (int)round(-min_val / i8_t->scale) - 128;
    
    if (z_point < -128) z_point = -128;
    if (z_point > 127) z_point = 127;
    i8_t->zero_point = (int8_t)z_point;
    
    // 3. Verileri dönüþtür ve TÝP DÖNÜÞÜMÜ uygula
    for(i = 0; i < size; i++) { // Burada da 'int' kaldýrdýk
        float val = f32_t->data.f32_data[i];
        int q_val = (int)round(val / i8_t->scale) + i8_t->zero_point;
        
        if (q_val > 127) q_val = 127;
        if (q_val < -128) q_val = -128;
        
        i8_t->data.i8_data[i] = (int8_t)q_val; 
    }
}

// INT8 -> FLOAT32 Geri Dönüþüm
void dequantize_tensor(Tensor* i8_t, Tensor* f32_t) {
    int size = i8_t->rows * i8_t->cols;
    int i; // HATA ÇÖZÜMÜ
    for(i = 0; i < size; i++) {
        f32_t->data.f32_data[i] = (i8_t->data.i8_data[i] - i8_t->zero_point) * i8_t->scale;
    }
}

int main() {
    int i; // HATA ÇÖZÜMÜ: main içindeki döngüler için tek bir tanýmlama
    
    printf("--- TinyML Tensor Quantization Demosu ---\n\n");
    
    Tensor weight_matrix_f32 = create_tensor(2, 2, TYPE_FLOAT32);
    
    weight_matrix_f32.data.f32_data[0] = 2.5f;
    weight_matrix_f32.data.f32_data[1] = -1.2f;
    weight_matrix_f32.data.f32_data[2] = 0.8f;
    weight_matrix_f32.data.f32_data[3] = 5.4f;
    
    printf("1. Orijinal Float32 Degerleri (Bellek: %d byte):\n", 4 * sizeof(float));
    for(i = 0; i < 4; i++) {
        printf("%f ", weight_matrix_f32.data.f32_data[i]);
    }
    printf("\n\n");
    
    Tensor weight_matrix_i8 = create_tensor(2, 2, TYPE_INT8);
    
    quantize_tensor(&weight_matrix_f32, &weight_matrix_i8);
    
    printf("2. Quantized INT8 Degerleri (Bellek: %d byte! -> Yuzde 75 tasarruf):\n", 4 * sizeof(int8_t));
    printf("Scale: %f, Zero Point: %d\n", weight_matrix_i8.scale, weight_matrix_i8.zero_point);
    for(i = 0; i < 4; i++) {
        printf("%d ", weight_matrix_i8.data.i8_data[i]);
    }
    printf("\n\n");
    
    Tensor test_f32 = create_tensor(2, 2, TYPE_FLOAT32);
    dequantize_tensor(&weight_matrix_i8, &test_f32);
    
    printf("3. De-quantized (Geri dondurulmus) Float32 Degerleri:\n");
    for(i = 0; i < 4; i++) {
        printf("%f ", test_f32.data.f32_data[i]);
    }
    printf("\n(Ufak sapmalar, quantization islemindeki veri kaybi (lossy compression) yuzundendir.)\n");
    
    free_tensor(&weight_matrix_f32);
    free_tensor(&weight_matrix_i8);
    free_tensor(&test_f32);

    return 0;
}
