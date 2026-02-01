#include "engine.hpp"
#include "attention.hpp"
#include <vector>
#include <memory>
#include <random>
#include <cmath>
#include <string>
#include <unordered_map>

// Vocabulário simples para classificação de sentimentos
class Vocabulary {
public:
    std::unordered_map<std::string, int> word_to_idx;
    std::vector<std::string> idx_to_word;
    int vocab_size;

    Vocabulary() {
        // Vocabulário básico para classificação de sentimentos
        std::vector<std::string> words = {
            "<PAD>", "<UNK>",  // Tokens especiais
            "good", "bad", "great", "terrible", "love", "hate",
            "amazing", "awful", "best", "worst", "like", "dislike",
            "happy", "sad", "excellent", "poor", "wonderful", "horrible",
            "fantastic", "disappointing", "nice", "ugly", "beautiful", "disgusting",
            "perfect", "failure", "success", "disaster", "brilliant", "stupid",
            "the", "a", "is", "was", "this", "that", "very", "really",
            "movie", "film", "book", "product", "service", "food", "place"
        };

        vocab_size = words.size();
        for (int i = 0; i < vocab_size; i++) {
            word_to_idx[words[i]] = i;
            idx_to_word.push_back(words[i]);
        }
    }

    int get_idx(const std::string& word) {
        auto it = word_to_idx.find(word);
        if (it != word_to_idx.end()) {
            return it->second;
        }
        return word_to_idx["<UNK>"];  // Unknown token
    }

    std::vector<int> encode(const std::vector<std::string>& words) {
        std::vector<int> indices;
        for (const auto& word : words) {
            indices.push_back(get_idx(word));
        }
        return indices;
    }
};

// Word Embeddings: Converte índices de palavras em vetores densos
class WordEmbedding {
public:
    Matrix embedding_matrix;  // (vocab_size x d_model)
    int vocab_size;
    int d_model;

    WordEmbedding(int vocab_size, int d_model) 
        : vocab_size(vocab_size), d_model(d_model),
          embedding_matrix(vocab_size, d_model) {
        
        // Inicialização aleatória dos embeddings
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(-0.1, 0.1);

        for (int i = 0; i < vocab_size; i++) {
            for (int j = 0; j < d_model; j++) {
                embedding_matrix.data[i][j] = std::make_shared<Value>(dis(gen));
            }
        }
    }

    // Converte uma sequência de índices em uma matriz de embeddings
    Matrix forward(const std::vector<int>& indices) {
        int seq_len = indices.size();
        Matrix output(seq_len, d_model);

        for (int i = 0; i < seq_len; i++) {
            int idx = indices[i];
            for (int j = 0; j < d_model; j++) {
                output.data[i][j] = embedding_matrix.data[idx][j];
            }
        }

        return output;
    }

    std::vector<std::shared_ptr<Value>> parameters() {
        std::vector<std::shared_ptr<Value>> params;
        for (int i = 0; i < vocab_size; i++) {
            for (int j = 0; j < d_model; j++) {
                params.push_back(embedding_matrix.data[i][j]);
            }
        }
        return params;
    }

    void zero_grad() {
        for (auto& p : parameters()) {
            p->grad = 0.0;
        }
    }
};

// Positional Encoding: Adiciona informação de posição aos embeddings
class PositionalEncoding {
public:
    int d_model;
    int max_len;

    PositionalEncoding(int d_model, int max_len = 100) 
        : d_model(d_model), max_len(max_len) {}

    // Calcula e adiciona positional encoding a uma matriz de embeddings
    void add_positional_encoding(Matrix& embeddings) {
        int seq_len = embeddings.rows;

        for (int pos = 0; pos < seq_len; pos++) {
            for (int i = 0; i < d_model; i++) {
                double angle;
                if (i % 2 == 0) {
                    // sin para posições pares
                    angle = pos / std::pow(10000.0, (2.0 * i) / d_model);
                    double pos_encoding = std::sin(angle);
                    auto pe_val = std::make_shared<Value>(pos_encoding);
                    embeddings.data[pos][i] = Value::add(embeddings.data[pos][i], pe_val);
                } else {
                    // cos para posições ímpares
                    angle = pos / std::pow(10000.0, (2.0 * (i - 1)) / d_model);
                    double pos_encoding = std::cos(angle);
                    auto pe_val = std::make_shared<Value>(pos_encoding);
                    embeddings.data[pos][i] = Value::add(embeddings.data[pos][i], pe_val);
                }
            }
        }
    }
};