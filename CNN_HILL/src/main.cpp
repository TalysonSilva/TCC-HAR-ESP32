#include <Arduino.h>
#include "cnn1d_wisdm_model.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
// =====================================================
// CONFIGURACAO DO MODELO
// =====================================================

constexpr int WINDOW_SIZE = 60;
constexpr int NUM_AXES = 3;
constexpr int NUM_INPUTS = WINDOW_SIZE * NUM_AXES;
constexpr int NUM_CLASSES = 6;

// Ajustavel caso AllocateTensors() nao consiga alocar memoria.
constexpr int TENSOR_ARENA_SIZE = 128 * 1024;

static uint8_t tensor_arena[TENSOR_ARENA_SIZE]
    __attribute__((aligned(16)));

// Ordem do LabelEncoder utilizado no treinamento.
const char* class_names[NUM_CLASSES] = {
    "Downstairs",
    "Jogging",
    "Sitting",
    "Standing",
    "Upstairs",
    "Walking"
};

// =====================================================
// VARIAVEIS TFLITE MICRO
// =====================================================

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;

TfLiteTensor* input_tensor = nullptr;
TfLiteTensor* output_tensor = nullptr;

bool model_ready = false;

// =====================================================
// COMUNICACAO SERIAL
// =====================================================

// 180 valores float podem ocupar alguns milhares de caracteres.
constexpr size_t SERIAL_BUFFER_SIZE = 4096;

char serial_buffer[SERIAL_BUFFER_SIZE];
size_t serial_index = 0;

// =====================================================
// INICIALIZACAO DA CNN
// =====================================================

void initializeModel() {

    Serial.println("CNN_INIT");

    model = tflite::GetModel(cnn1d_wisdm_model);

    if (model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("ERR,SCHEMA_VERSION");
        return;
    }

    // Registra os operadores TFLite Micro.
    static tflite::MicroMutableOpResolver<9> op_resolver;

    if (op_resolver.AddConv2D() != kTfLiteOk ||
        op_resolver.AddMaxPool2D() != kTfLiteOk ||
        op_resolver.AddFullyConnected() != kTfLiteOk ||
        op_resolver.AddSoftmax() != kTfLiteOk ||
        op_resolver.AddExpandDims() != kTfLiteOk ||
        op_resolver.AddPack() != kTfLiteOk ||
        op_resolver.AddReshape() != kTfLiteOk ||
        op_resolver.AddShape() != kTfLiteOk ||
        op_resolver.AddStridedSlice() != kTfLiteOk) {

        Serial.println("ERR,REGISTER_OPERATORS");
        return;
    }

    static tflite::MicroInterpreter static_interpreter(
        model,
        op_resolver,
        tensor_arena,
        TENSOR_ARENA_SIZE
    );

    interpreter = &static_interpreter;

    // Aloca os tensores.
    if (interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("ERR,ALLOCATE_TENSORS");
        return;
    }

    input_tensor = interpreter->input(0);
    output_tensor = interpreter->output(0);

    if (input_tensor == nullptr || output_tensor == nullptr) {
        Serial.println("ERR,NULL_TENSOR");
        return;
    }

    // Verifica formato de entrada.
    if (input_tensor->type != kTfLiteFloat32) {
        Serial.println("ERR,INPUT_NOT_FLOAT32");
        return;
    }

    // Verifica formato de saida.
    if (output_tensor->type != kTfLiteFloat32) {
        Serial.println("ERR,OUTPUT_NOT_FLOAT32");
        return;
    }

    if (input_tensor->bytes != NUM_INPUTS * sizeof(float)) {
        Serial.println("ERR,INPUT_SIZE");
        return;
    }

    if (output_tensor->bytes != NUM_CLASSES * sizeof(float)) {
        Serial.println("ERR,OUTPUT_SIZE");
        return;
    }

    Serial.print("ARENA_USED,");
    Serial.println(interpreter->arena_used_bytes());

    Serial.print("MODEL_SIZE,");
    Serial.println(cnn1d_wisdm_model_len);

    model_ready = true;

    Serial.println("READY,CNN,180,6");
}

// =====================================================
// INFERENCIA
// =====================================================

void runInference() {

    // Copia os 180 valores para o tensor de entrada.
    // A ordem e: amostra 0 XYZ, amostra 1 XYZ, ...
    for (int i = 0; i < NUM_INPUTS; i++) {
        input_tensor->data.f[i] = strtof(
            serial_buffer + 0, nullptr
        );
    }
}

// =====================================================
// PROCESSAMENTO DA AMOSTRA
// =====================================================

void processSample() {

    if (!model_ready) {
        Serial.println("ERR,MODEL_NOT_READY");
        return;
    }

    int value_count = 0;

    char* token = strtok(serial_buffer, ",");

    while (token != nullptr) {

        if (value_count >= NUM_INPUTS) {
            Serial.println("ERR,TOO_MANY_VALUES");
            return;
        }

        char* end_pointer = nullptr;
        float value = strtof(token, &end_pointer);

        if (end_pointer == token || *end_pointer != '\0') {
            Serial.println("ERR,PARSE");
            return;
        }

        input_tensor->data.f[value_count] = value;

        value_count++;

        token = strtok(nullptr, ",");
    }

    if (value_count != NUM_INPUTS) {
        Serial.print("ERR,COUNT,");
        Serial.println(value_count);
        return;
    }

    // Mede somente o tempo de inferencia da CNN.
    uint32_t start_time = micros();

    TfLiteStatus status = interpreter->Invoke();

    uint32_t inference_time = micros() - start_time;

    if (status != kTfLiteOk) {
        Serial.println("ERR,INVOKE");
        return;
    }

    // Seleciona a classe com maior probabilidade.
    int predicted_class = 0;
    float best_score = output_tensor->data.f[0];

    for (int i = 1; i < NUM_CLASSES; i++) {

        float score = output_tensor->data.f[i];

        if (score > best_score) {
            best_score = score;
            predicted_class = i;
        }
    }

    // Protocolo: OK,classe,latencia_us
    Serial.print("OK,");
    Serial.print(predicted_class);
    Serial.print(",");
    Serial.println(inference_time);
}

// =====================================================
// RECEPCAO SERIAL
// =====================================================

void readSerialData() {

    while (Serial.available() > 0) {

        char c = Serial.read();

        // Ignora retorno de carro.
        if (c == '\r') {
            continue;
        }

        // Nova linha: amostra completa.
        if (c == '\n') {

            serial_buffer[serial_index] = '\0';

            if (serial_index > 0) {
                processSample();
            }

            serial_index = 0;
            continue;
        }

        // Protecao contra estouro do buffer.
        if (serial_index < SERIAL_BUFFER_SIZE - 1) {
            serial_buffer[serial_index++] = c;
        } else {
            serial_index = 0;
            Serial.println("ERR,BUFFER_OVERFLOW");
        }
    }
}

// =====================================================
// SETUP
// =====================================================

void setup() {

    Serial.begin(115200);

    delay(2000);

    Serial.println();
    Serial.println("ESP32-S3 CNN-1D HIL");

    initializeModel();
}

// =====================================================
// LOOP
// =====================================================

void loop() {

    readSerialData();
}
