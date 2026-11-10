#include <Arduino.h>

#include <string.h>

#include "random_forest_wisdm.h"


Eloquent::ML::Port::RandomForest classificador;

// Configuração do protocolo
const uint8_t NUM_FEATURES = 15;
const size_t BUFFER_SIZE = 256;

char buffer[BUFFER_SIZE];
size_t bufferIndex = 0;
bool bufferOverflow = false;



// 1. Processa uma mensagem recebida pela serial
void processarMensagem(char *mensagem) {

    float features[NUM_FEATURES];

    char *cursor = mensagem;

    // Lê e valida as 15 características
    for (uint8_t i = 0; i < NUM_FEATURES; i++) {

        while (*cursor == ' ' || *cursor == '\t') {
            cursor++;
        }

        char *fim;

        float valor = strtof(cursor, &fim);

        // Não houve conversão
        if (fim == cursor) {
            Serial.println("ERR,PARSE");
            return;
        }

        // Rejeita valores inválidos
        if (!isfinite(valor)) {
            Serial.println("ERR,VALUE");
            return;
        }

        features[i] = valor;
        cursor = fim;

        while (*cursor == ' ' || *cursor == '\t') {
            cursor++;
        }

        // As primeiras 14 características devem
        // terminar com vírgula
        if (i < NUM_FEATURES - 1) {

            if (*cursor != ',') {
                Serial.println("ERR,COUNT");
                return;
            }

            cursor++;
        }
    }

    // Não permite características extras
    while (*cursor == ' ' || *cursor == '\t') {
        cursor++;
    }

    if (*cursor != '\0') {
        Serial.println("ERR,COUNT");
        return;
    }

    
    // 2. Executa a inferência e mede a latência

    unsigned long inicio = micros();

    int predicao = classificador.predict(features);

    unsigned long fim = micros();

    unsigned long latencia = fim - inicio;

    // 3. Retorna o resultado ao Python
    Serial.print("OK,");
    Serial.print(predicao);
    Serial.print(",");
    Serial.println(latencia);
}


// 4. Inicialização do ESP32-S3-Super-mini
void setup() {

    Serial.begin(115200);

    delay(1500);
    
    Serial.println("READY,RF,15,6");
}


// 5. Recepção contínua de mensagens
void loop() {

    while (Serial.available() > 0) {

        char caractere = Serial.read();

        // Ignorar retorno de carro
        if (caractere == '\r') {
            continue;
        }

        // Detectar final da mensagem
        if (caractere == '\n') {

            if (bufferOverflow) {
                Serial.println("ERR,OVERFLOW");
            }
            else if (bufferIndex > 0) {

                // Finalizar a string
                buffer[bufferIndex] = '\0';

                // Processar as 15 features
                processarMensagem(buffer);
            }

            // Preparar buffer para próxima mensagem
            bufferIndex = 0;
            bufferOverflow = false;

        }
        else {

            // Armazenar caracteres recebidos
            if (bufferIndex < BUFFER_SIZE - 1) {

                buffer[bufferIndex++] = caractere;

            }
            else {

                // Buffer cheio
                bufferOverflow = true;
            }
        }
    }
}