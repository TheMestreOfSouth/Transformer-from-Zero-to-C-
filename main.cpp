#include "transformer.hpp"
#include <iostream>
#include <vector>
#include <string>

int main() {
    std::cout << "=== Transformer Sentiment Classifier ===" << std::endl;
    std::cout << std::endl;

    // Configuração do modelo
    int d_model = 32;      // Dimensão dos embeddings
    int num_heads = 4;     // Número de cabeças de atenção
    int d_ff = 64;         // Dimensão do feed-forward
    int num_classes = 1;   // Classificação binária (positivo/negativo)

    // Criar vocabulário
    Vocabulary vocab;
    std::cout << "Vocabulário criado com " << vocab.vocab_size << " palavras" << std::endl;

    // Criar o modelo
    TransformerClassifier model(vocab.vocab_size, d_model, num_heads, d_ff, num_classes);
    std::cout << "Modelo criado com " << model.parameters().size() << " parâmetros" << std::endl;
    std::cout << std::endl;

    // Dataset de treinamento (sentimentos)
    std::vector<std::pair<std::vector<std::string>, double>> dataset = {
        // Positivos (target = 1.0)
        {{"this", "movie", "is", "great"}, 1.0},
        {{"love", "this", "film"}, 1.0},
        {{"amazing", "product"}, 1.0},
        {{"the", "best", "service"}, 1.0},
        {{"wonderful", "experience"}, 1.0},
        {{"excellent", "food"}, 1.0},
        {{"brilliant", "movie"}, 1.0},
        {{"fantastic", "place"}, 1.0},
        
        // Negativos (target = -1.0)
        {{"this", "movie", "is", "terrible"}, -1.0},
        {{"hate", "this", "film"}, -1.0},
        {{"awful", "product"}, -1.0},
        {{"the", "worst", "service"}, -1.0},
        {{"horrible", "experience"}, -1.0},
        {{"disgusting", "food"}, -1.0},
        {{"stupid", "movie"}, -1.0},
        {{"disappointing", "place"}, -1.0}
    };

    std::cout << "=== Iniciando Treinamento ===" << std::endl;
    std::cout << "Dataset: " << dataset.size() << " exemplos" << std::endl;
    std::cout << std::endl;

    double learning_rate = 0.01;
    int epochs = 50;

    for (int epoch = 0; epoch < epochs; epoch++) {
        double total_loss = 0.0;
        
        for (auto& example : dataset) {
            // Converter palavras para índices
            std::vector<int> input_ids = vocab.encode(example.first);
            double target = example.second;

            // Forward pass
            auto prediction = model.forward(input_ids);

            // Calcular loss (Mean Squared Error)
            auto target_val = std::make_shared<Value>(target);
            auto diff = Value::add(prediction, Value::mul(target_val, std::make_shared<Value>(-1.0)));
            auto loss = Value::mul(diff, diff);

            total_loss += loss->data;

            // Backward pass
            model.zero_grad();
            loss->backward();

            // Update (Gradient Descent)
            for (auto& p : model.parameters()) {
                p->data += -learning_rate * p->grad;
            }
        }

        if (epoch % 5 == 0) {
            std::cout << "Epoch " << epoch << " | Loss: " << total_loss / dataset.size() << std::endl;
        }
    }

    std::cout << std::endl;
    std::cout << "=== Treinamento Finalizado ===" << std::endl;
    std::cout << std::endl;

    // Testar o modelo
    std::cout << "=== Testando Predições ===" << std::endl;
    std::cout << std::endl;

    std::vector<std::pair<std::vector<std::string>, std::string>> test_cases = {
        {{"great", "movie"}, "Positivo"},
        {{"terrible", "film"}, "Negativo"},
        {{"love", "this"}, "Positivo"},
        {{"hate", "this"}, "Negativo"},
        {{"excellent", "service"}, "Positivo"},
        {{"awful", "experience"}, "Negativo"}
    };

    for (auto& test : test_cases) {
        std::vector<int> input_ids = vocab.encode(test.first);
        auto prediction = model.forward(input_ids);
        
        std::cout << "Input: ";
        for (auto& word : test.first) {
            std::cout << word << " ";
        }
        std::cout << std::endl;
        std::cout << "Predição: " << prediction->data << " | Esperado: " << test.second << std::endl;
        std::cout << std::endl;
    }

    std::cout << "=== Modelo Transformer Funcionando! ===" << std::endl;
    std::cout << std::endl;
    std::cout << "Arquitetura implementada:" << std::endl;
    std::cout << "- Self-Attention Mechanism" << std::endl;
    std::cout << "- Multi-Head Attention (" << num_heads << " heads)" << std::endl;
    std::cout << "- Positional Encoding" << std::endl;
    std::cout << "- Feed-Forward Network" << std::endl;
    std::cout << "- Layer Normalization" << std::endl;
    std::cout << "- Residual Connections" << std::endl;

    return 0;
}