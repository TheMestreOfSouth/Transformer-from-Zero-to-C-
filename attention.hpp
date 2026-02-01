#include "engine.hpp"
#include <vector>
#include <memory>
#include <cmath>
#include <random>

// Classe para representar uma matriz de Values
class Matrix {
public:
    std::vector<std::vector<std::shared_ptr<Value>>> data;
    int rows, cols;

    Matrix(int r, int c) : rows(r), cols(c) {
        data.resize(rows);
        for (int i = 0; i < rows; i++) {
            data[i].resize(cols);
            for (int j = 0; j < cols; j++) {
                data[i][j] = std::make_shared<Value>(0.0);
            }
        }
    }

    // Multiplicação de matrizes
    static Matrix matmul(const Matrix& a, const Matrix& b) {
        if (a.cols != b.rows) {
            throw std::runtime_error("Dimensões incompatíveis para multiplicação");
        }
        
        Matrix result(a.rows, b.cols);
        for (int i = 0; i < a.rows; i++) {
            for (int j = 0; j < b.cols; j++) {
                auto sum = std::make_shared<Value>(0.0);
                for (int k = 0; k < a.cols; k++) {
                    auto prod = Value::mul(a.data[i][k], b.data[k][j]);
                    sum = Value::add(sum, prod);
                }
                result.data[i][j] = sum;
            }
        }
        return result;
    }

    // Transpose
    Matrix transpose() const {
        Matrix result(cols, rows);
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                result.data[j][i] = data[i][j];
            }
        }
        return result;
    }

    // Softmax por linha
    void softmax_rows() {
        for (int i = 0; i < rows; i++) {
            // Encontrar max para estabilidade numérica
            double max_val = data[i][0]->data;
            for (int j = 1; j < cols; j++) {
                if (data[i][j]->data > max_val) {
                    max_val = data[i][j]->data;
                }
            }

            // Calcular exp e soma
            std::vector<std::shared_ptr<Value>> exps;
            auto sum = std::make_shared<Value>(0.0);
            
            for (int j = 0; j < cols; j++) {
                auto shifted = Value::add(data[i][j], std::make_shared<Value>(-max_val));
                auto exp_val = Value::exp(shifted);
                exps.push_back(exp_val);
                sum = Value::add(sum, exp_val);
            }

            // Dividir pela soma
            for (int j = 0; j < cols; j++) {
                // exp / sum
                auto inv_sum = Value::pow(sum, -1.0);
                data[i][j] = Value::mul(exps[j], inv_sum);
            }
        }
    }

    // Escalar toda matriz por um valor
    void scale(double factor) {
        auto scale_val = std::make_shared<Value>(factor);
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                data[i][j] = Value::mul(data[i][j], scale_val);
            }
        }
    }
};

// Self-Attention
class SelfAttention {
public:
    Matrix W_q, W_k, W_v;  // Matrizes de projeção (Query, Key, Value)
    int d_model;           // Dimensão do modelo
    int d_k;               // Dimensão das queries/keys

    SelfAttention(int d_model, int d_k) 
        : d_model(d_model), d_k(d_k), 
          W_q(d_model, d_k), W_k(d_model, d_k), W_v(d_model, d_k) {
        
        // Inicialização aleatória das matrizes de peso
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(-0.1, 0.1);

        for (int i = 0; i < d_model; i++) {
            for (int j = 0; j < d_k; j++) {
                W_q.data[i][j] = std::make_shared<Value>(dis(gen));
                W_k.data[i][j] = std::make_shared<Value>(dis(gen));
                W_v.data[i][j] = std::make_shared<Value>(dis(gen));
            }
        }
    }

    // Forward pass: X é uma matriz (seq_len x d_model)
    Matrix forward(const Matrix& X) {
        // Q = X * W_q  (seq_len x d_k)
        Matrix Q = Matrix::matmul(X, W_q);
        
        // K = X * W_k  (seq_len x d_k)
        Matrix K = Matrix::matmul(X, W_k);
        
        // V = X * W_v  (seq_len x d_k)
        Matrix V = Matrix::matmul(X, W_v);

        // Attention scores = Q * K^T  (seq_len x seq_len)
        Matrix K_T = K.transpose();
        Matrix scores = Matrix::matmul(Q, K_T);

        // Escalar por sqrt(d_k)
        double scale_factor = 1.0 / std::sqrt(d_k);
        scores.scale(scale_factor);

        // Aplicar softmax
        scores.softmax_rows();

        // Output = Attention * V  (seq_len x d_k)
        Matrix output = Matrix::matmul(scores, V);

        return output;
    }

    // Coletar todos os parâmetros
    std::vector<std::shared_ptr<Value>> parameters() {
        std::vector<std::shared_ptr<Value>> params;
        
        for (int i = 0; i < W_q.rows; i++) {
            for (int j = 0; j < W_q.cols; j++) {
                params.push_back(W_q.data[i][j]);
                params.push_back(W_k.data[i][j]);
                params.push_back(W_v.data[i][j]);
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

// Multi-Head Attention
class MultiHeadAttention {
public:
    std::vector<SelfAttention> heads;
    Matrix W_o;  // Matriz de projeção final
    int num_heads;
    int d_model;
    int d_k;

    MultiHeadAttention(int d_model, int num_heads) 
        : d_model(d_model), num_heads(num_heads), 
          d_k(d_model / num_heads), W_o(d_model, d_model) {
        
        // Criar múltiplas cabeças de atenção
        for (int i = 0; i < num_heads; i++) {
            heads.push_back(SelfAttention(d_model, d_k));
        }

        // Inicializar W_o
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(-0.1, 0.1);

        for (int i = 0; i < d_model; i++) {
            for (int j = 0; j < d_model; j++) {
                W_o.data[i][j] = std::make_shared<Value>(dis(gen));
            }
        }
    }

    Matrix forward(const Matrix& X) {
        // Aplicar cada cabeça de atenção
        std::vector<Matrix> head_outputs;
        for (auto& head : heads) {
            head_outputs.push_back(head.forward(X));
        }

        // Concatenar as saídas (simplificado: apenas soma)
        Matrix concat(X.rows, d_model);
        for (int i = 0; i < X.rows; i++) {
            int offset = 0;
            for (auto& head_out : head_outputs) {
                for (int j = 0; j < d_k; j++) {
                    concat.data[i][offset + j] = head_out.data[i][j];
                }
                offset += d_k;
            }
        }

        // Projeção final
        Matrix output = Matrix::matmul(concat, W_o);
        return output;
    }

    std::vector<std::shared_ptr<Value>> parameters() {
        std::vector<std::shared_ptr<Value>> params;
        
        // Parâmetros de todas as cabeças
        for (auto& head : heads) {
            auto head_params = head.parameters();
            params.insert(params.end(), head_params.begin(), head_params.end());
        }
        
        // Parâmetros de W_o
        for (int i = 0; i < W_o.rows; i++) {
            for (int j = 0; j < W_o.cols; j++) {
                params.push_back(W_o.data[i][j]);
            }
        }
        
        return params;
    }

    void zero_grad() {
        for (auto& head : heads) {
            head.zero_grad();
        }
        for (int i = 0; i < W_o.rows; i++) {
            for (int j = 0; j < W_o.cols; j++) {
                W_o.data[i][j]->grad = 0.0;
            }
        }
    }
};