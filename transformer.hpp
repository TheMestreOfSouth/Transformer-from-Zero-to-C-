#include "attention.hpp"
#include "embedding.hpp"
#include <vector>
#include <memory>
#include <random>

// Feed-Forward Network (duas camadas lineares com ReLU no meio)
class FeedForward {
public:
    Matrix W1, W2;
    Matrix b1, b2;
    int d_model;
    int d_ff;

    FeedForward(int d_model, int d_ff) 
        : d_model(d_model), d_ff(d_ff),
          W1(d_model, d_ff), W2(d_ff, d_model),
          b1(1, d_ff), b2(1, d_model) {
        
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(-0.1, 0.1);

        // Inicializar W1, W2, b1, b2
        for (int i = 0; i < d_model; i++) {
            for (int j = 0; j < d_ff; j++) {
                W1.data[i][j] = std::make_shared<Value>(dis(gen));
            }
        }

        for (int i = 0; i < d_ff; i++) {
            for (int j = 0; j < d_model; j++) {
                W2.data[i][j] = std::make_shared<Value>(dis(gen));
            }
            b1.data[0][i] = std::make_shared<Value>(dis(gen));
        }

        for (int j = 0; j < d_model; j++) {
            b2.data[0][j] = std::make_shared<Value>(dis(gen));
        }
    }

    Matrix forward(const Matrix& X) {
        // Primeira camada: X * W1 + b1
        Matrix hidden = Matrix::matmul(X, W1);
        
        // Adicionar bias e aplicar ReLU
        for (int i = 0; i < hidden.rows; i++) {
            for (int j = 0; j < hidden.cols; j++) {
                hidden.data[i][j] = Value::add(hidden.data[i][j], b1.data[0][j]);
                hidden.data[i][j] = Value::relu(hidden.data[i][j]);
            }
        }

        // Segunda camada: hidden * W2 + b2
        Matrix output = Matrix::matmul(hidden, W2);
        for (int i = 0; i < output.rows; i++) {
            for (int j = 0; j < output.cols; j++) {
                output.data[i][j] = Value::add(output.data[i][j], b2.data[0][j]);
            }
        }

        return output;
    }

    std::vector<std::shared_ptr<Value>> parameters() {
        std::vector<std::shared_ptr<Value>> params;
        
        for (int i = 0; i < W1.rows; i++) {
            for (int j = 0; j < W1.cols; j++) {
                params.push_back(W1.data[i][j]);
            }
        }
        
        for (int i = 0; i < W2.rows; i++) {
            for (int j = 0; j < W2.cols; j++) {
                params.push_back(W2.data[i][j]);
            }
        }
        
        for (int j = 0; j < b1.cols; j++) {
            params.push_back(b1.data[0][j]);
        }
        
        for (int j = 0; j < b2.cols; j++) {
            params.push_back(b2.data[0][j]);
        }
        
        return params;
    }

    void zero_grad() {
        for (auto& p : parameters()) {
            p->grad = 0.0;
        }
    }
};

// Layer Normalization (simplificado)
class LayerNorm {
public:
    int d_model;
    std::vector<std::shared_ptr<Value>> gamma, beta;

    LayerNorm(int d_model) : d_model(d_model) {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::normal_distribution<> dis(1.0, 0.02);

        for (int i = 0; i < d_model; i++) {
            gamma.push_back(std::make_shared<Value>(dis(gen)));
            beta.push_back(std::make_shared<Value>(0.0));
        }
    }

    Matrix forward(const Matrix& X) {
        Matrix output(X.rows, X.cols);
        
        for (int i = 0; i < X.rows; i++) {
            // Calcular média
            double mean = 0.0;
            for (int j = 0; j < X.cols; j++) {
                mean += X.data[i][j]->data;
            }
            mean /= X.cols;

            // Calcular variância
            double variance = 0.0;
            for (int j = 0; j < X.cols; j++) {
                double diff = X.data[i][j]->data - mean;
                variance += diff * diff;
            }
            variance /= X.cols;

            // Normalizar e aplicar gamma/beta
            double std_dev = std::sqrt(variance + 1e-5);
            for (int j = 0; j < X.cols; j++) {
                double normalized = (X.data[i][j]->data - mean) / std_dev;
                auto norm_val = std::make_shared<Value>(normalized);
                auto scaled = Value::mul(norm_val, gamma[j]);
                output.data[i][j] = Value::add(scaled, beta[j]);
            }
        }

        return output;
    }

    std::vector<std::shared_ptr<Value>> parameters() {
        std::vector<std::shared_ptr<Value>> params;
        params.insert(params.end(), gamma.begin(), gamma.end());
        params.insert(params.end(), beta.begin(), beta.end());
        return params;
    }

    void zero_grad() {
        for (auto& p : parameters()) {
            p->grad = 0.0;
        }
    }
};

// Transformer Encoder Block
class TransformerEncoderBlock {
public:
    MultiHeadAttention attention;
    FeedForward feed_forward;
    LayerNorm norm1, norm2;
    int d_model;

    TransformerEncoderBlock(int d_model, int num_heads, int d_ff)
        : d_model(d_model),
          attention(d_model, num_heads),
          feed_forward(d_model, d_ff),
          norm1(d_model),
          norm2(d_model) {}

    Matrix forward(const Matrix& X) {
        // Self-Attention + Residual Connection + Layer Norm
        Matrix attn_output = attention.forward(X);
        
        // Residual connection
        Matrix residual1(X.rows, X.cols);
        for (int i = 0; i < X.rows; i++) {
            for (int j = 0; j < X.cols; j++) {
                residual1.data[i][j] = Value::add(X.data[i][j], attn_output.data[i][j]);
            }
        }
        
        Matrix norm1_output = norm1.forward(residual1);

        // Feed-Forward + Residual Connection + Layer Norm
        Matrix ff_output = feed_forward.forward(norm1_output);
        
        Matrix residual2(norm1_output.rows, norm1_output.cols);
        for (int i = 0; i < norm1_output.rows; i++) {
            for (int j = 0; j < norm1_output.cols; j++) {
                residual2.data[i][j] = Value::add(norm1_output.data[i][j], ff_output.data[i][j]);
            }
        }

        Matrix output = norm2.forward(residual2);
        return output;
    }

    std::vector<std::shared_ptr<Value>> parameters() {
        std::vector<std::shared_ptr<Value>> params;
        
        auto attn_params = attention.parameters();
        params.insert(params.end(), attn_params.begin(), attn_params.end());
        
        auto ff_params = feed_forward.parameters();
        params.insert(params.end(), ff_params.begin(), ff_params.end());
        
        auto norm1_params = norm1.parameters();
        params.insert(params.end(), norm1_params.begin(), norm1_params.end());
        
        auto norm2_params = norm2.parameters();
        params.insert(params.end(), norm2_params.begin(), norm2_params.end());
        
        return params;
    }

    void zero_grad() {
        attention.zero_grad();
        feed_forward.zero_grad();
        norm1.zero_grad();
        norm2.zero_grad();
    }
};

// Transformer completo para classificação
class TransformerClassifier {
public:
    WordEmbedding embedding;
    PositionalEncoding pos_encoding;
    TransformerEncoderBlock encoder;
    Matrix classifier_head;  // Camada final para classificação
    int d_model;
    int num_classes;

    TransformerClassifier(int vocab_size, int d_model, int num_heads, int d_ff, int num_classes)
        : d_model(d_model), num_classes(num_classes),
          embedding(vocab_size, d_model),
          pos_encoding(d_model),
          encoder(d_model, num_heads, d_ff),
          classifier_head(d_model, num_classes) {
        
        // Inicializar classifier head
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(-0.1, 0.1);

        for (int i = 0; i < d_model; i++) {
            for (int j = 0; j < num_classes; j++) {
                classifier_head.data[i][j] = std::make_shared<Value>(dis(gen));
            }
        }
    }

    std::shared_ptr<Value> forward(const std::vector<int>& input_ids) {
        // 1. Word Embeddings
        Matrix embedded = embedding.forward(input_ids);

        // 2. Positional Encoding
        pos_encoding.add_positional_encoding(embedded);

        // 3. Transformer Encoder
        Matrix encoded = encoder.forward(embedded);

        // 4. Pooling (média das representações)
        std::vector<std::shared_ptr<Value>> pooled(d_model);
        for (int j = 0; j < d_model; j++) {
            auto sum = std::make_shared<Value>(0.0);
            for (int i = 0; i < encoded.rows; i++) {
                sum = Value::add(sum, encoded.data[i][j]);
            }
            auto count = std::make_shared<Value>((double)encoded.rows);
            pooled[j] = Value::mul(sum, Value::pow(count, -1.0));
        }

        // 5. Classificação (simplificado: apenas primeira classe)
        auto logit = std::make_shared<Value>(0.0);
        for (int j = 0; j < d_model; j++) {
            auto weighted = Value::mul(pooled[j], classifier_head.data[j][0]);
            logit = Value::add(logit, weighted);
        }

        return logit;
    }

    std::vector<std::shared_ptr<Value>> parameters() {
        std::vector<std::shared_ptr<Value>> params;
        
        auto emb_params = embedding.parameters();
        params.insert(params.end(), emb_params.begin(), emb_params.end());
        
        auto enc_params = encoder.parameters();
        params.insert(params.end(), enc_params.begin(), enc_params.end());
        
        for (int i = 0; i < classifier_head.rows; i++) {
            for (int j = 0; j < classifier_head.cols; j++) {
                params.push_back(classifier_head.data[i][j]);
            }
        }
        
        return params;
    }

    void zero_grad() {
        embedding.zero_grad();
        encoder.zero_grad();
        for (int i = 0; i < classifier_head.rows; i++) {
            for (int j = 0; j < classifier_head.cols; j++) {
                classifier_head.data[i][j]->grad = 0.0;
            }
        }
    }
};