using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

// ════════════════════════════════════════════════════════════════════════════════
// 🎓 BANCO DE DADOS VETORIAL COM WORD2VEC + RAG
// ════════════════════════════════════════════════════════════════════════════════
//
// 📚 O QUE ESTE PROGRAMA FAZ?
// ────────────────────────────────────────────────────────────────────────────────
// Este é um BANCO VETORIAL EDUCACIONAL completo que implementa:
//
//    1. WORD2VEC      → Aprendizado de embeddings semânticos (Machine Learning)
//    2. VECTOR DB     → Armazenamento e busca por similaridade
//    3. RAG           → Retrieval Augmented Generation (busca + contexto)
//    4. CHUNKING      → Divisão inteligente de documentos
//    5. PERSISTÊNCIA  → Salvar/carregar banco em JSON
//
// ────────────────────────────────────────────────────────────────────────────────
// 🔄 FLUXO COMPLETO:
// ────────────────────────────────────────────────────────────────────────────────
//
//    1. DOCUMENTOS (texto simples)
//            ↓
//    2. WORD2VEC TRAINING (aprender palavras)
//            └─> BuildVocabulary()  → Conta frequências, cria word↔id mapping
//            └─> Train()            → Otimiza embeddings (5 epochs)
//            ↓
//    3. CHUNKING (divisão em pedaços)
//            └─> ChunkText()        → Divide em ~220 chars com overlap de 60
//            ↓
//    4. EMBEDDING (texto → vetor)
//            └─> EmbedText()        → Converte chunk em vetor de 100 números
//            ↓
//    5. STORAGE (armazenar)
//            └─> AddDocument()      → Salva: ID + Texto + Vetor + Metadados
//            ↓
//    6. SEARCH (busca semântica)
//            └─> Search()           → Calcula cosine(query, chunks)
//            ↓
//    7. RAG (montar contexto para LLM)
//            └─> BuildContext()     → Monta contexto + citações
//
// ────────────────────────────────────────────────────────────────────────────────
// 🆚 COMPARAÇÃO: WORD2VEC vs TF-IDF
// ────────────────────────────────────────────────────────────────────────────────
//
// ❌ ANTES (TF-IDF):
//    - Pesa palavras por frequência inversa (estatística simples)
//    - NÃO aprende relações semânticas ("banco" ≠ "database")
//    - Vetores são determinísticos (sempre iguais para mesma palavra)
//    - Não entende sinônimos ou contexto
//
// ✅ AGORA (Word2Vec):
//    - Aprende representações semânticas via Machine Learning
//    - Palavras similares têm vetores PRÓXIMOS ("banco" ≈ "database")
//    - Treinamento baseado em CONTEXTO (palavras ao redor)
//    - Muito mais poderoso para busca semântica!
//
// ────────────────────────────────────────────────────────────────────────────────
// 📊 EXEMPLO VISUAL:
// ────────────────────────────────────────────────────────────────────────────────
//
// PERGUNTA: "Como funciona busca vetorial?"
//
//    1. Vetorizar pergunta:
//       "Como funciona busca vetorial?" → [0.23, -0.56, 0.78, ..., 0.12]
//
//    2. Calcular similaridade com todos os chunks:
//       Chunk A (sobre RAG):        cosine = 0.89 ⭐⭐⭐ ALTA!
//       Chunk B (sobre PostgreSQL): cosine = 0.54 ⭐⭐
//       Chunk C (sobre pão):        cosine = 0.12 ⭐   BAIXA!
//
//    3. Retornar top 6 chunks mais similares
//
//    4. Montar contexto para LLM:
//       "[Fonte: docA | chunk 2] RAG transforma documentos em embeddings..."
//       "[Fonte: docA | chunk 0] Qdrant é usado para busca por similaridade..."
//
//    5. [Em produção] Enviar para LLM:
//       Prompt: "Pergunta: Como funciona busca vetorial?
//                Contexto: [chunks recuperados]
//                Responda com base no contexto."
//
// ════════════════════════════════════════════════════════════════════════════════

// ════════════════════════════════════════════════════════════════════════════════
// ⚙️ CONFIGURAÇÕES DO SISTEMA
// ════════════════════════════════════════════════════════════════════════════════

// ────────────────────────────────────────────────────────────────────────────────
// WORD2VEC_DIM: Dimensão dos embeddings (tamanho do vetor)
// ────────────────────────────────────────────────────────────────────────────────
// VALOR: 100 números por palavra
//
// POR QUÊ 100?
//    - Menor (50):  Mais rápido, mas perde expressividade
//    - Ideal (100): Balanço entre performance e qualidade
//    - Maior (300): Mais expressivo, mas mais lento e usa mais memória
//
// COMPARAÇÃO:
//    - Word2Vec original (Google): 300 dim
//    - FastText: 100-300 dim
//    - BERT: 768 dim
//    - GPT embeddings: 1536 dim
const int WORD2VEC_DIM = 100;

// ────────────────────────────────────────────────────────────────────────────────
// WORD2VEC_FILE: Nome do arquivo do modelo Word2Vec
// ────────────────────────────────────────────────────────────────────────────────
// NOTA: Atualmente não salvamos o modelo Word2Vec (apenas os chunks finais)
//       Em produção, você salvaria o modelo treinado para reutilizar
const string WORD2VEC_FILE = "word2vec_model.json";

// ────────────────────────────────────────────────────────────────────────────────
// FILE: Nome do arquivo do banco de dados vetorial
// ────────────────────────────────────────────────────────────────────────────────
// CONTEÚDO: Array JSON de chunks com:
//    - Id:       "docA:0", "docA:1", ...
//    - Text:     Texto original do chunk
//    - Vector:   Array de 100 floats (embedding)
//    - Metadata: { docId, title, category, chunkIndex }
const string FILE = "store_chunks.json";

// ════════════════════════════════════════════════════════════════════════════════
// 🎯 PARÂMETROS DO SISTEMA RAG
// ════════════════════════════════════════════════════════════════════════════════

// ────────────────────────────────────────────────────────────────────────────────
// TOP_CHUNKS: Quantos chunks retornar na busca
// ────────────────────────────────────────────────────────────────────────────────
// VALOR: 6 chunks
//
// POR QUÊ 6?
//    - Poucos (2-3):  Pode perder informação importante
//    - Ideal (5-10):  Balanço entre contexto e foco
//    - Muitos (20+):  Muito contexto = ruído + custo alto de tokens
//
// NOTA: Em produção, pode ser dinâmico baseado em score threshold
const int TOP_CHUNKS = 6;

// ────────────────────────────────────────────────────────────────────────────────
// MAX_CONTEXT_CHARS: Limite de caracteres do contexto enviado ao LLM
// ────────────────────────────────────────────────────────────────────────────────
// VALOR: 900 caracteres (~225 tokens)
//
// POR QUÊ LIMITAR?
//    1. CUSTO:     LLMs cobram por token (menos contexto = menos $)
//    2. QUALIDADE: Contexto muito grande pode confundir o modelo
//    3. FOCO:      Força seleção apenas da informação mais relevante
//
// CONVERSÃO APROXIMADA:
//    - 900 chars  ≈ 225 tokens (português)
//    - 4000 chars ≈ 1000 tokens
//
// LIMITES TÍPICOS DE LLMs:
//    - GPT-3.5-turbo:  16,385 tokens total (prompt + resposta)
//    - GPT-4:          128,000 tokens
//    - Claude 3:       200,000 tokens
const int MAX_CONTEXT_CHARS = 900;

// ════════════════════════════════════════════════════════════════════════════════
// 🤖 INSTANCIAÇÃO DO MODELO WORD2VEC
// ════════════════════════════════════════════════════════════════════════════════
//
// PARÂMETROS EXPLICADOS:
// ────────────────────────────────────────────────────────────────────────────────
//
// 1. embeddingDim: 100
//    └─> Tamanho do vetor (100 números por palavra)
//        Cada palavra será representada por 100 floats
//
// 2. minCount: 2
//    └─> Ignora palavras raras (frequência < 2)
//        EXEMPLO: Se "typo" aparece 1 vez, é descartada
//        MOTIVO: Palavras raras são geralmente ruído ou erros
//
// 3. windowSize: 5
//    └─> Contexto de ±5 palavras
//        EXEMPLO: "banco [de] dados vetorial" → contexto de "de" inclui 5 antes e 5 depois
//        MAIOR = aprende relações mais distantes, mas pode perder foco
//        MENOR = apenas palavras muito próximas (mais preciso, menos geral)
//
// 4. negativeSamples: 15
//    └─> Usa 15 palavras aleatórias como contraste
//        Para cada par positivo (centro, contexto), sorteia 15 negativos
//        PAPER ORIGINAL: Recomenda 5-20 para datasets pequenos, 2-5 para grandes
//
// 5. learningRate: 0.025
//    └─> Taxa de aprendizado inicial (diminui durante treinamento)
//        VALOR ALTO (0.1):   Converge rápido, mas pode oscilar
//        VALOR IDEAL (0.025): Balanço entre velocidade e estabilidade
//        VALOR BAIXO (0.001): Lento, mas muito estável
//
var word2vec = new Word2VecModel(
    embeddingDim: WORD2VEC_DIM,
    minCount: 2,
    windowSize: 5,
    negativeSamples: 15,
    learningRate: 0.025f
);

// ════════════════════════════════════════════════════════════════════════════════
// 💾 INSTANCIAÇÃO DO VECTOR STORE (BANCO VETORIAL)
// ════════════════════════════════════════════════════════════════════════════════
//
// VectorStore é responsável por:
//    1. Armazenar chunks (texto + vetor + metadados)
//    2. Fazer chunking de documentos (divisão em pedaços)
//    3. Vetorizar textos usando Word2Vec
//    4. Buscar por similaridade (cosine)
//    5. Persistir em JSON
//
var store = new VectorStore(WORD2VEC_DIM, word2vec);

// ════════════════════════════════════════════════════════════════════════════════
// 🔄 CARREGAR OU CRIAR BANCO DE DADOS
// ════════════════════════════════════════════════════════════════════════════════
//
// LÓGICA:
//    1. Se store_chunks.json existe → CARREGA (rápido! ⚡)
//    2. Se NÃO existe → CRIA novo banco (lento, só primeira vez)
//
// PRIMEIRA EXECUÇÃO:
//    - Treina Word2Vec (~10 segundos)
//    - Cria chunks e vetoriza (~2 segundos)
//    - Salva em JSON (~0.5 segundos)
//
// EXECUÇÕES SEGUINTES:
//    - Carrega JSON (~0.1 segundos) 🚀
//
if (File.Exists(FILE))
{
    // ════════════════════════════════════════════════════════════════════════════
    // ✅ BANCO JÁ EXISTE - CARREGAMENTO RÁPIDO
    // ════════════════════════════════════════════════════════════════════════════
    //
    // AÇÃO: Carrega chunks do arquivo JSON
    // TEMPO: ~0.1 segundos (muito rápido! ⚡)
    //
    // O QUE É CARREGADO:
    //    - Todos os chunks (ID + Texto + Vetor + Metadados)
    //    - Vetores já calculados (não precisa treinar Word2Vec novamente!)
    //
    store.Load(FILE);
    Console.WriteLine($"Carregado: {FILE} (chunks={store.Count})");
}
else
{
    // ════════════════════════════════════════════════════════════════════════════
    // 🆕 BANCO NÃO EXISTE - CRIAR DO ZERO
    // ════════════════════════════════════════════════════════════════════════════
    //
    // AÇÃO: Criar novo banco com 3 documentos de exemplo
    // TEMPO: ~15 segundos (só acontece na primeira vez!)
    //
    // ETAPAS:
    //    1. Definir documentos de exemplo
    //    2. Treinar Word2Vec com todos os textos
    //    3. Adicionar documentos ao banco (chunking + embedding)
    //    4. Salvar em JSON
    //
    
    // ────────────────────────────────────────────────────────────────────────────
    // 📄 DOCUMENTO 1: Sobre Qdrant e RAG (Categoria: AI)
    // ────────────────────────────────────────────────────────────────────────────
    //
    // TÓPICOS: Banco vetorial, RAG, embeddings, chunking, metadados
    //
    // POR QUE ESTE DOC?
    //    - Demonstra busca semântica sobre conceitos de IA
    //    - Vocabulário técnico: "embeddings", "vetores", "similaridade"
    //    - Permite testar filtro por categoria (category=ai)
    //
    var docA = """
    Qdrant é um banco vetorial usado para busca por similaridade. Em sistemas de RAG,
    você transforma documentos em embeddings e salva no banco. Depois, ao receber uma pergunta,
    você gera o embedding da pergunta e busca os vetores mais próximos. É comum armazenar também metadados
    como categoria, fonte e docId. A escolha de chunking influencia muito a qualidade, porque chunks
    grandes demais trazem ruído e chunks pequenos demais perdem contexto.
    """;

    // ────────────────────────────────────────────────────────────────────────────
    // 📄 DOCUMENTO 2: Sobre PostgreSQL e pgvector (Categoria: DB)
    // ────────────────────────────────────────────────────────────────────────────
    //
    // TÓPICOS: Banco relacional, pgvector, busca vetorial, arquitetura
    //
    // POR QUE ESTE DOC?
    //    - Contraste com docA (ambos sobre bancos, mas contextos diferentes)
    //    - Demonstra que Word2Vec aprende que "PostgreSQL" e "Qdrant" são similares
    //    - Permite testar filtro por categoria (category=db)
    //
    var docB = """
    PostgreSQL é um banco relacional muito popular. Ele suporta índices, transações e extensões.
    Para busca vetorial dentro do Postgres, existe a extensão pgvector, que permite salvar vetores e
    consultar por similaridade. Em alguns cenários, isso simplifica a arquitetura por manter dados e
    vetores no mesmo lugar, mas a performance e as opções de indexação variam de acordo com o caso.
    """;

    // ────────────────────────────────────────────────────────────────────────────
    // 📄 DOCUMENTO 3: Receita de Pão de Queijo (Categoria: Culinária)
    // ────────────────────────────────────────────────────────────────────────────
    //
    // TÓPICOS: Receita, culinária, ingredientes, preparo
    //
    // POR QUE ESTE DOC?
    //    - Vocabulário COMPLETAMENTE diferente dos outros (teste de filtro!)
    //    - Demonstra que busca semântica NÃO retorna este doc para perguntas de tech
    //    - Prova que o sistema funciona com domínios diversos
    //    - Permite testar filtro por categoria (category=culinaria)
    //
    var docC = """
    Pão de queijo é uma receita tradicional brasileira, feita com polvilho, ovos, queijo e leite.
    A textura depende do tipo de queijo e do ponto da massa. Para congelar, modele as bolinhas e leve ao freezer.
    Depois, asse direto do congelador. O segredo é não exagerar no líquido para a massa não ficar mole.
    """;

    // ════════════════════════════════════════════════════════════════════════════
    // 🤖 TREINAMENTO DO WORD2VEC
    // ════════════════════════════════════════════════════════════════════════════
    //
    // ⚠️ IMPORTANTE: Antes de adicionar documentos ao banco, PRECISAMOS treinar o Word2Vec!
    //
    // POR QUÊ?
    //    - Word2Vec precisa "conhecer" todas as palavras do corpus
    //    - Aprende embeddings analisando contexto (palavras ao redor)
    //    - Só depois de treinado, pode converter textos em vetores
    //
    // PROCESSO:
    //    1. BuildVocabulary() → Escaneia textos, conta frequências, cria word↔id
    //    2. Train()           → Otimiza embeddings (Skip-gram + Negative Sampling)
    //
    // RESULTADO:
    //    Palavras similares terão vetores próximos!
    //    EXEMPLO: "banco" e "database" ficam próximos no espaço vetorial
    //
    Console.WriteLine("\n[Word2Vec] Preparando dados para treinamento...");
    var trainingTexts = new List<string> { docA, docB, docC };
    
    // ────────────────────────────────────────────────────────────────────────────
    // ETAPA 1: Construir Vocabulário (BuildVocabulary)
    // ────────────────────────────────────────────────────────────────────────────
    //
    // O QUE FAZ:
    //    1. Tokeniza todos os documentos
    //       "Qdrant é um banco" → ["qdrant", "é", "um", "banco"]
    //
    //    2. Conta frequência de cada palavra
    //       {"qdrant": 2, "banco": 5, "é": 10, ...}
    //
    //    3. Filtra palavras raras (freq < minCount=2)
    //       Remove typos e palavras que aparecem 1 única vez
    //
    //    4. Cria mapeamento bidirecional
    //       word2id: {"qdrant": 0, "banco": 1, ...}
    //       id2word: {0: "qdrant", 1: "banco", ...}
    //
    //    5. Inicializa matrizes W_in e W_out
    //       W_in:  [vocabSize × embeddingDim] com valores aleatórios pequenos
    //       W_out: [vocabSize × embeddingDim] com zeros
    //
    // TEMPO: ~0.5 segundos
    //
    Console.WriteLine("[Word2Vec] BuildVocabulary: Contando frequências...");
    word2vec.BuildVocabulary(trainingTexts);
    Console.WriteLine($"[Word2Vec] Vocabulário criado com {word2vec.GetVocabularySize()} palavras únicas");

    // ────────────────────────────────────────────────────────────────────────────
    // ETAPA 2: Treinar Embeddings (Train)
    // ────────────────────────────────────────────────────────────────────────────
    //
    // O QUE FAZ:
    //    1. Gera pares Skip-gram (palavra_central, contexto)
    //       "banco vetorial usado" → (vetorial, banco), (vetorial, usado)
    //
    //    2. Para cada par positivo (w, c):
    //       a) Calcula pred = sigmoid(dot(W_in[w], W_out[c]))
    //       b) Atualiza W_in[w] e W_out[c] para AUMENTAR similaridade
    //
    //    3. Para cada k=15 pares negativos (w, neg):
    //       a) Sorteia palavra aleatória (ex: "pão")
    //       b) Atualiza W_in[w] e W_out[neg] para DIMINUIR similaridade
    //
    //    4. Repete por 5 epochs (passa pelos dados 5 vezes)
    //       Learning rate diminui gradualmente (annealing): 0.025 → 0.005
    //
    // MATEMÁTICA:
    //    Loss:      -[label × log(pred) + (1-label) × log(1-pred)]
    //    Gradient:  grad = pred - label
    //    Update:    W_in  -= lr × grad × W_out
    //               W_out -= lr × grad × W_in
    //
    // TEMPO: ~10 segundos
    //
    Console.WriteLine("[Word2Vec] Train: Iniciando treinamento (5 épocas)...");
    word2vec.Train(trainingTexts, epochs: 5);
    Console.WriteLine("[Word2Vec] Treinamento concluído!");

    // ════════════════════════════════════════════════════════════════════════════
    // 💾 ADICIONAR DOCUMENTOS AO BANCO VETORIAL
    // ════════════════════════════════════════════════════════════════════════════
    //
    // AGORA que o Word2Vec está treinado, podemos adicionar documentos!
    //
    // PARA CADA DOCUMENTO, O BANCO VAI:
    //    1. CHUNKING:   Dividir em pedaços de ~220 chars (overlap=60)
    //    2. EMBEDDING:  Converter cada chunk em vetor de 100 floats
    //    3. STORAGE:    Armazenar: ID + Texto + Vetor + Metadados
    //
    // ────────────────────────────────────────────────────────────────────────────
    // Adicionar DOCUMENTO A (Qdrant/RAG)
    // ────────────────────────────────────────────────────────────────────────────
    //
    // PARÂMETROS:
    //    docId:    "docA"                          → Identificador único
    //    title:    "Guia rápido de Qdrant e RAG"  → Título descritivo
    //    content:  docA                            → Texto completo
    //    metadata: { category: "ai", lang: "pt" }  → Metadados para filtro
    //
    // O QUE ACONTECE:
    //    1. ChunkText() divide docA em 2-3 chunks
    //    2. Para cada chunk:
    //       a) ID:       "docA:0", "docA:1", ...
    //       b) Vector:   word2vec.EmbedText(chunk) → [0.12, -0.34, ..., 0.78]
    //       c) Metadata: { docId, title, category, chunkIndex }
    //    3. Armazena em memória (lista _chunks)
    //
    store.AddDocument("docA", "Guia rápido de Qdrant e RAG", docA,
        new() { ["category"] = "ai", ["lang"] = "pt" });

    // ────────────────────────────────────────────────────────────────────────────
    // Adicionar DOCUMENTO B (PostgreSQL/pgvector)
    // ────────────────────────────────────────────────────────────────────────────
    //
    // METADADOS DIFERENTES: category="db" (permite filtrar buscas)
    //
    store.AddDocument("docB", "Introdução a PostgreSQL e pgvector", docB,
        new() { ["category"] = "db", ["lang"] = "pt" });

    // ────────────────────────────────────────────────────────────────────────────
    // Adicionar DOCUMENTO C (Pão de Queijo)
    // ────────────────────────────────────────────────────────────────────────────
    //
    // METADADOS DIFERENTES: category="culinaria"
    //
    // PROPÓSITO:
    //    Demonstrar que busca semântica NÃO retorna este doc para perguntas tech!
    //    Exemplo: "Como funciona RAG?" → score baixo para chunks de culinária
    //
    store.AddDocument("docC", "Receita: Pão de queijo", docC,
        new() { ["category"] = "culinaria", ["lang"] = "pt" });

    // ════════════════════════════════════════════════════════════════════════════
    // 💾 SALVAR BANCO EM JSON
    // ════════════════════════════════════════════════════════════════════════════
    //
    // AÇÃO: Serializa todos os chunks em store_chunks.json
    //
    // FORMATO JSON:
    //    [
    //      {
    //        "Id": "docA:0",
    //        "Text": "Qdrant é um banco vetorial...",
    //        "Vector": [0.12, -0.34, 0.56, ...],  // 100 floats
    //        "Metadata": { "docId": "docA", "category": "ai", ... }
    //      },
    //      ...
    //    ]
    //
    // POR QUÊ SALVAR?
    //    - Não precisa treinar Word2Vec novamente nas próximas execuções
    //    - Carregamento rápido (~0.1s vs ~15s)
    //    - Banco persistente entre execuções
    //
    // TEMPO: ~0.5 segundos
    //
    store.Save(FILE);
    Console.WriteLine($"Criado e salvo: {FILE} (chunks={store.Count})");
}

// ════════════════════════════════════════════════════════════════════════════════
// 🎯 DEMONSTRAÇÃO RAG - PERGUNTAS E RESPOSTAS
// ════════════════════════════════════════════════════════════════════════════════
//
// Agora que o banco está pronto (carregado ou criado), vamos fazer perguntas!
//
// FLUXO RAG COMPLETO:
//    1. PERGUNTA do usuário
//    2. RETRIEVE: Busca chunks similares por vetor
//    3. FILTER:   Aplica filtros de metadados (opcional)
//    4. RANK:     Ordena por score de similaridade
//    5. CONTEXT:  Monta contexto formatado para LLM
//    6. [GENERATE]: LLM gera resposta (simulado aqui)
//

// ────────────────────────────────────────────────────────────────────────────────
// PERGUNTA 1: Sobre RAG e chunking (filtro: category=ai)
// ────────────────────────────────────────────────────────────────────────────────
    // - Tokeniza todos os documentos
    // - Conta frequência de cada palavra
    // - Filtra palavras raras (< minCount)
    // - Cria mapeamento palavra ↔ índice
    Console.WriteLine("[Word2Vec] BuildVocabulary: Contando frequências...");
    word2vec.BuildVocabulary(trainingTexts);
    Console.WriteLine($"[Word2Vec] Vocabulário criado com {word2vec.GetVocabularySize()} palavras únicas");

    // ETAPA 2: Treinar os embeddings
    // - Gera pares (centerWord, contextWord) usando sliding window
    // - Para cada par, faz negative sampling
    // - Otimiza W_in e W_out usando gradient descent
    // - Learning rate diminui a cada época (annealing)
    Console.WriteLine("[Word2Vec] Train: Iniciando treinamento (5 épocas)...");
    word2vec.Train(trainingTexts, epochs: 5);
    Console.WriteLine("[Word2Vec] Treinamento concluído!");

    // Agora que o Word2Vec está treinado, adiciona os documentos ao banco
    // Os embeddings serão gerados usando o modelo treinado!

    // Adiciona docA ao banco vetorial
    // O banco vai:
    // 1. Dividir o texto em chunks (pedaços)
    // 2. Converter cada chunk em um vetor usando Word2Vec
    // 3. Armazenar o vetor junto com metadados (categoria, título, etc.)
    store.AddDocument("docA", "Guia rápido de Qdrant e RAG", docA,
        new() { ["category"] = "ai", ["lang"] = "pt" });

    // Adiciona docB ao banco
    store.AddDocument("docB", "Introdução a PostgreSQL e pgvector", docB,
        new() { ["category"] = "db", ["lang"] = "pt" });

    // Adiciona docC ao banco
    store.AddDocument("docC", "Receita: Pão de queijo", docC,
        new() { ["category"] = "culinaria", ["lang"] = "pt" });

    // Salva o banco em arquivo JSON para não perder
    store.Save(FILE);
    Console.WriteLine($"Criado e salvo: {FILE} (chunks={store.Count})");
}

// ════════════════════════════════════════════════════════════════════════════════
// 🎯 DEMONSTRAÇÃO RAG - PERGUNTAS E RESPOSTAS
// ════════════════════════════════════════════════════════════════════════════════

// ────────────────────────────────────────────────────────────────────────────────
// PERGUNTA 1: Sobre RAG e chunking (filtro: category=ai)
// ────────────────────────────────────────────────────────────────────────────────
//
// OBJETIVO: Testar busca semântica em documentos de IA
//
// EXPECTATIVA:
//    - Retorna chunks de docA (sobre Qdrant e RAG)
//    - NÃO retorna docB (PostgreSQL) nem docC (pão de queijo)
//    - Score alto para chunks que mencionam "RAG" e "chunking"
//
AskWithRag(
    question: "Explique rapidamente o que é RAG e por que chunking importa.",
    filter: new() { ["category"] = "ai" }
);

// ────────────────────────────────────────────────────────────────────────────────
// PERGUNTA 2: Sobre PostgreSQL e vetores (filtro: category=db)
// ────────────────────────────────────────────────────────────────────────────────
//
// OBJETIVO: Testar filtro por categoria + busca semântica
//
// EXPECTATIVA:
//    - Retorna chunks de docB (PostgreSQL e pgvector)
//    - NÃO retorna docA nem docC (filtro category=db)
//    - Score alto para chunks com "PostgreSQL", "pgvector", "vetores"
//
AskWithRag(
    question: "Como guardar vetores no PostgreSQL?",
    filter: new() { ["category"] = "db" }
);

// ────────────────────────────────────────────────────────────────────────────────
// PERGUNTA 3: Sobre culinária (filtro: category=culinaria)
// ────────────────────────────────────────────────────────────────────────────────
//
// OBJETIVO: Demonstrar que sistema funciona com domínios diversos
//
// EXPECTATIVA:
//    - Retorna chunks de docC (pão de queijo)
//    - NÃO retorna docA nem docB (filtro category=culinaria)
//    - Score alto para chunks com "congelar", "freezer"
//
AskWithRag(
    question: "Qual é o segredo para congelar pão de queijo sem dar errado?",
    filter: new() { ["category"] = "culinaria" }
);

// ────────────────────────────────────────────────────────────────────────────────
// PERGUNTA 4: Busca geral sem filtro
// ────────────────────────────────────────────────────────────────────────────────
//
// OBJETIVO: Testar busca semântica SEM filtro de categoria
//
// EXPECTATIVA:
//    - Retorna chunks de TODOS os documentos
//    - Ordenados por similaridade (cosine score)
//    - Provavelmente mais chunks de docA e docB (vocabulário técnico)
//    - Chunks de docC terão score baixo (vocabulário diferente)
//
AskWithRag(
    question: "Como funciona busca por similaridade usando embeddings?",
    filter: null
);

// ════════════════════════════════════════════════════════════════════════════════
// 🔧 FUNÇÃO AskWithRag - ORQUESTRAÇÃO DO FLUXO RAG
// ════════════════════════════════════════════════════════════════════════════════
//
// RESPONSABILIDADE:
//    Implementa o fluxo completo de RAG (Retrieval Augmented Generation)
//
// ETAPAS:
//    1. RETRIEVE:  Busca chunks similares no banco vetorial
//    2. CONTEXT:   Monta contexto formatado para LLM
//    3. CITATIONS: Rastreia fontes da informação
//    4. [GENERATE]: Envia para LLM (simulado aqui)
//
void AskWithRag(string question, Dictionary<string, string>? filter)
{
    Console.WriteLine("\n====================================================");
    Console.WriteLine($"PERGUNTA: {question}");
    Console.WriteLine(filter is null ? "FILTRO: (nenhum)" : $"FILTRO: {FormatMeta(filter)}");

    // ════════════════════════════════════════════════════════════════════════════
    // ETAPA 1: RETRIEVE (R em RAG) - BUSCA VETORIAL
    // ════════════════════════════════════════════════════════════════════════════
    //
    // O QUE FAZ:
    //    1. Vetoriza a pergunta usando Word2Vec
    //       "Como funciona RAG?" → [0.23, -0.56, 0.78, ..., 0.12]
    //
    //    2. Calcula similaridade (cosine) com TODOS os chunks
    //       Para cada chunk:
    //          score = cosine(query_vector, chunk_vector)
    //
    //    3. Aplica filtro de metadados (se houver)
    //       Exemplo: category=ai → só considera chunks com category=ai
    //
    //    4. Ordena por score (decrescente) e retorna top K
    //       TOP_CHUNKS = 6 → retorna os 6 mais similares
    //
    // RESULTADO:
    //    Lista de SearchResult com:
    //       - Id:       "docA:0", "docA:1", ...
    //       - Text:     Texto original do chunk
    //       - Score:    0.0 a 1.0 (similaridade do cosseno)
    //       - Metadata: { docId, title, category, ... }
    //
    var retrieved = store.Search(question, TOP_CHUNKS, filter);

    // ════════════════════════════════════════════════════════════════════════════
    // ETAPA 2: BUILD CONTEXT (A em RAG) - MONTAR CONTEXTO
    // ════════════════════════════════════════════════════════════════════════════
    //
    // O QUE FAZ:
    //    1. Pega os chunks recuperados (top 6)
    //    2. Monta string formatada para o LLM:
    //       "[Fonte: docA | chunk 2 | Guia de RAG]
    //        RAG transforma documentos em embeddings..."
    //
    //    3. Limita a MAX_CONTEXT_CHARS caracteres
    //       - Evita estourar limite de tokens do LLM
    //       - Economiza $ (LLMs cobram por token)
    //
    //    4. Coleta citações (rastreabilidade)
    //       ["docA#chunk=2", "docA#chunk=0", ...]
    //
    // RESULTADO:
    //    RagContext {
    //       ContextText: string formatado para LLM
    //       Citations:   lista de fontes ["docA#chunk=2", ...]
    //    }
    //
    var ctx = Rag.BuildContext(retrieved, MAX_CONTEXT_CHARS);

    // ════════════════════════════════════════════════════════════════════════════
    // ETAPA 3: MOSTRAR CONTEXTO (o que seria enviado ao LLM)
    // ════════════════════════════════════════════════════════════════════════════
    //
    // PROPÓSITO: Demonstração didática
    //
    // EM PRODUÇÃO, VOCÊ FARIA:
    //    var response = await openai.ChatCompletions.CreateAsync(
    //        messages: [
    //            new("system", "Você responde perguntas com base no contexto."),
    //            new("user", $"Pergunta: {question}\n\nContexto:\n{ctx.ContextText}")
    //        ]
    //    );
    //
    Console.WriteLine("\n--- CONTEXTO (o que iria para o LLM) ---");
    Console.WriteLine(ctx.ContextText);

    // ════════════════════════════════════════════════════════════════════════════
    // ETAPA 4: MOSTRAR CITAÇÕES (rastreabilidade)
    // ════════════════════════════════════════════════════════════════════════════
    //
    // PROPÓSITO:
    //    - Permite verificar fontes da informação
    //    - Auditoria: saber de onde veio cada pedaço da resposta
    //    - Transparência: usuário pode conferir documentos originais
    //
    // EXEMPLO:
    //    - docA#chunk=2 → Chunk 2 do documento A
    //    - docB#chunk=0 → Chunk 0 do documento B
    //
    Console.WriteLine("\n--- CITACOES ---");
    foreach (var c in ctx.Citations)
        Console.WriteLine($"- {c}");

    // ════════════════════════════════════════════════════════════════════════════
    // ETAPA 5: RESPOSTA SIMULADA (sem LLM real)
    // ════════════════════════════════════════════════════════════════════════════
    //
    // NOTA: Este projeto é didático, então NÃO usa LLM real!
    //
    // SIMULAÇÃO:
    //    - Pega os 2 chunks mais similares
    //    - Concatena seus textos
    //    - Retorna como "resposta"
    //
    // EM PRODUÇÃO:
    //    Aqui você teria a resposta gerada pelo LLM (GPT, Claude, etc.)
    //
    Console.WriteLine("\n--- RESPOSTA (SEM LLM, só demonstrativa) ---");
    Console.WriteLine(Rag.NaiveAnswer(retrieved));
}

// ════════════════════════════════════════════════════════════════════════════════
// 🛠️ HELPER: FormatMeta - Formata metadados para exibição
// ════════════════════════════════════════════════════════════════════════════════
//
// EXEMPLO:
//    { "category": "ai", "lang": "pt" } → "category=ai, lang=pt"
//
static string FormatMeta(Dictionary<string, string> m) =>
    string.Join(", ", m.Select(kv => $"{kv.Key}={kv.Value}"));

// ════════════════════════════════════════════════════════════════════════════════
// 🧰 CLASSE RAG - HELPERS PARA RETRIEVAL AUGMENTED GENERATION
// ════════════════════════════════════════════════════════════════════════════════

static class Rag
{
    // ────────────────────────────────────────────────────────────────────────────
    // RECORD: RagContext - Resultado da montagem de contexto
    // ────────────────────────────────────────────────────────────────────────────
    //
    // CAMPOS:
    //    ContextText: String formatada para enviar ao LLM
    //    Citations:   Lista de fontes ["docA#chunk=2", ...]
    //
    public record RagContext(string ContextText, List<string> Citations);

    // ────────────────────────────────────────────────────────────────────────────
    // BuildContext: Monta contexto formatado para LLM
    // ────────────────────────────────────────────────────────────────────────────
    //
    // ENTRADA:
    //    chunks:   Lista de SearchResult (chunks encontrados)
    //    maxChars: Limite de caracteres (ex: 900)
    //
    // SAÍDA:
    //    RagContext com texto formatado + citações
    //
    // LÓGICA:
    //    1. Ordena chunks por score (maior primeiro)
    //    2. Para cada chunk (enquanto não estourar maxChars):
    //       a) Adiciona cabeçalho: "[Fonte: docA | chunk 2 | Título]"
    //       b) Adiciona texto do chunk
    //       c) Registra citação: "docA#chunk=2"
    //    3. Retorna contexto montado + lista de citações
    //
    public static RagContext BuildContext(List<SearchResult> chunks, int maxChars)
    {
        var sb = new StringBuilder();
        var citations = new List<string>();

        int used = 0;

        foreach (var ch in chunks.OrderByDescending(x => x.Score))
        {
            var docId = ch.Metadata.GetValueOrDefault("docId", "?");
            var title = ch.Metadata.GetValueOrDefault("title", "?");
            var idx = ch.Metadata.GetValueOrDefault("chunkIndex", "?");

            var header = $"[Fonte: {docId} | chunk {idx} | {title}]\n";
            var body = ch.Text.Trim() + "\n\n";

            if (used + header.Length + body.Length > maxChars)
                break;

            sb.Append(header);
            sb.Append(body);

            used += header.Length + body.Length;
            citations.Add($"{docId}#chunk={idx}");
        }

        return new RagContext(sb.ToString().Trim(), citations);
    }

    // Uma “resposta fake” só pra mostrar fluxo sem LLM:
    // pega 1-2 chunks top e concatena frases.
    public static string NaiveAnswer(List<SearchResult> chunks)
    {
        if (chunks.Count == 0) return "Não encontrei contexto suficiente.";

        var top = chunks
            .OrderByDescending(x => x.Score)
            .Take(2)
            .Select(x => x.Text.Trim());

        return string.Join(" ", top);
    }

    // Extension-like helper
    private static string GetValueOrDefault(this Dictionary<string, string> d, string key, string fallback)
        => d.TryGetValue(key, out var v) ? v : fallback;
}

// ------------------- TF-IDF Calculator -------------------

// ================================================================================
// ================================================================================
// RECORDS: Estruturas de dados para armazenar chunks e resultados
// ================================================================================

// Chunk: Um pedaço de documento vetorizado
// Id: identificador único (ex: "docA:0", "docA:1")
// Text: o texto original do chunk
// Vector: array de 256 floats (o embedding do chunk)
// Metadata: informações extras (docId, título, categoria, etc.)
record Chunk(string Id, string Text, float[] Vector, Dictionary<string, string> Metadata);

// SearchResult: Resultado de uma busca vetorial
// Score: similaridade do cosseno entre o vetor da pergunta e o vetor do chunk (0 a 1)
// Os campos Id, Text, Metadata vêm do chunk encontrado
record SearchResult(string Id, string Text, float Score, Dictionary<string, string> Metadata);

// ChunkDto: Data Transfer Object para serializar chunks em JSON
// Usamos isso para salvar/carregar o banco de dados
record ChunkDto(string Id, string Text, float[] Vector, Dictionary<string, string> Metadata);

// ================================================================================
// CLASSE VectorStore: O banco de dados vetorial
// ================================================================================
// Responsabilidades:
// 1. Armazenar chunks com seus embeddings (vetores)
// 2. Fazer chunking (dividir documentos grandes)
// 3. Vetorizar textos (converter para números)
// 4. Buscar por similaridade (encontrar chunks similares)
// 5. Persistência (salvar/carregar em JSON)

// ================================================================================
// CLASSE VectorStore: O banco de dados vetorial
// ================================================================================
// Responsabilidades:
// 1. Armazenar chunks com seus embeddings (vetores)
// 2. Fazer chunking (dividir documentos grandes)
// 3. Vetorizar textos usando Word2Vec
// 4. Buscar por similaridade (encontrar chunks similares)
// 5. Persistência (salvar/carregar em JSON)

class VectorStore(int dim, Word2VecModel? word2vec = null)
{
    // Opções para serialização JSON (formatação legível)
    readonly JsonSerializerOptions _jsonSerializerOptions = new() { WriteIndented = true };
    
    // ────────────────────────────────────────────────────────────────────────────
    // CAMPOS PRIVADOS
    // ────────────────────────────────────────────────────────────────────────────
    
    // dim: dimensão do vetor (100 números por chunk com Word2Vec)
    private readonly int _dim = dim;
    
    // word2vec: modelo treinado (não é nulo)
    private readonly Word2VecModel _word2vec = word2vec ?? throw new ArgumentNullException(nameof(word2vec));
    
    // ────────────────────────────────────────────────────────────────────────────
    // CONSTANTES DE CHUNKING
    // ────────────────────────────────────────────────────────────────────────────
    // CHUNK_MAX_CHARS: Tamanho máximo de cada chunk
    // Chunks pequenos = mais contexto em buscas, mas mais armazenamento
    // Chunks grandes = menos armazenamento, mas contexto pode perder detalhes
    const int CHUNK_MAX_CHARS = 220;
    
    // CHUNK_OVERLAP_CHARS: Sobreposição entre chunks
    // Garante que informação importante na fronteira não seja perdida
    // Exemplo: "...RAG é importante. Chunking" pode aparecer em 2 chunks diferentes
    const int CHUNK_OVERLAP_CHARS = 60;
    
    // Lista de todos os chunks no banco
    // Cada chunk tem: ID, texto, vetor de 256 floats, e metadados
    private readonly List<Chunk> _chunks = [];

    // Propriedade: Retorna a quantidade de chunks no banco
    public int Count => _chunks.Count;

    // ────────────────────────────────────────────────────────────────────────────
    // AddDocument: Adiciona um DOCUMENTO inteiro ao banco
    // ────────────────────────────────────────────────────────────────────────────
    // ENTRADA:
    // - docId: Identificador único (ex: "docA")
    // - title: Título do documento
    // - content: Conteúdo completo do documento (pode ser muito longo)
    // - metadata: Informações extras (category, lang, etc.)
    // 
    // LÓGICA:
    // 1. Divide o documento em chunks (pedaços) para armazenamento eficiente
    // 2. Cada chunk recebe um ID único (ex: "docA:0", "docA:1")
    // 3. Adiciona metadados a cada chunk (docId original, título, índice)
    // 4. Vetoriza cada chunk usando Word2Vec
    public void AddDocument(string docId, string title, string content, Dictionary<string, string>? metadata = null)
    {
        metadata ??= [];

        // ETAPA 1: CHUNKING - Divide documento em pedaços
        var chunks = ChunkText(content, CHUNK_MAX_CHARS, CHUNK_OVERLAP_CHARS);

        // ETAPA 2: Adiciona cada chunk ao banco
        for (int i = 0; i < chunks.Count; i++)
        {
            // Copia metadados e adiciona informações do documento
            var meta = new Dictionary<string, string>(metadata)
            {
                ["docId"] = docId,
                ["title"] = title,
                ["chunkIndex"] = i.ToString()
            };

            var id = $"{docId}:{i}";
            AddChunk(id, chunks[i], meta);
        }
    }

    // ────────────────────────────────────────────────────────────────────────────
    // AddChunk: Adiciona um CHUNK individual (uso interno)
    // ────────────────────────────────────────────────────────────────────────────
    // Nota: Este método é chamado por AddDocument para cada chunk
    public void AddChunk(string id, string text, Dictionary<string, string>? metadata = null)
    {
        metadata ??= [];
        
        // Vetoriza o texto (converte em vetor de 256 números)
        var vector = Embed(text, _dim);
        
        // Adiciona à lista de chunks
        _chunks.Add(new Chunk(id, text, vector, metadata));
    }

    // ────────────────────────────────────────────────────────────────────────────
    // Search: Busca por similaridade vetorial (o coração do sistema!)
    // ────────────────────────────────────────────────────────────────────────────
    // ENTRADA:
    // - query: A pergunta do usuário (string)
    // - topK: Quantos chunks retornar (ex: 6)
    // - filter: Filtro por metadados (ex: category=ai)
    // 
    // SAÍDA: Lista dos K chunks mais similares, ordenados por relevância
    // 
    // LÓGICA:
    // 1. Converte a pergunta em vetor usando TF-IDF
    // 2. Calcula similaridade do cosseno entre pergunta e cada chunk
    // 3. Aplica filtro de metadados (se houver)
    // 4. Retorna os K mais similares em ordem decrescente
    public List<SearchResult> Search(string query, int topK, Dictionary<string, string>? filter)
    {
        // ETAPA 1: Vetoriza a pergunta usando TF-IDF
        var qv = Embed(query, _dim);

        // ETAPA 2: Começa com todos os chunks
        IEnumerable<Chunk> candidates = _chunks;

        // ETAPA 3: Aplica filtro de metadados (se houver)
        // Exemplo: category=ai → só retorna chunks com category=ai
        if (filter is not null && filter.Count > 0)
            candidates = candidates.Where(c => MatchesAll(c.Metadata, filter));

        // ETAPA 4: Calcula similaridade e retorna top K
        return [.. candidates
            // Cria SearchResult com o score de similaridade
            .Select(c => new SearchResult(c.Id, c.Text, Cosine(qv, c.Vector), c.Metadata))
            // Ordena por maior score (mais similar)
            .OrderByDescending(x => x.Score)
            // Pega apenas os K primeiros
            .Take(topK)];
    }

    // ────────────────────────────────────────────────────────────────────────────
    // MatchesAll: Verifica se um chunk combina com TODOS os filtros
    // ────────────────────────────────────────────────────────────────────────────
    // Exemplo: Se filtro é {category=ai, lang=pt}, o chunk precisa ter AMBOS
    private static bool MatchesAll(Dictionary<string, string> meta, Dictionary<string, string> filter)
    {
        foreach (var (k, v) in filter)
        {
            // Se a chave não existe no metadata, não combina
            if (!meta.TryGetValue(k, out var mv)) return false;
            
            // Se o valor é diferente (case-insensitive), não combina
            if (!string.Equals(mv, v, StringComparison.OrdinalIgnoreCase)) return false;
        }
        return true;
    }

    // ────────────────────────────────────────────────────────────────────────────
    // Save: Persiste o banco de dados em arquivo JSON
    // ────────────────────────────────────────────────────────────────────────────
    // PARA QUÊ: Não perder os chunks quando o programa fecha
    // COMO: Serializa lista de chunks em formato JSON
    // 
    // ARQUIVO GERADO: store_chunks.json (legível, pode abrir em qualquer editor)
    // Cada chunk: ID, texto original, vetor de 256 floats, metadados
    public void Save(string path)
    {
        // Converte Chunks em ChunkDto (para serialização)
        // ChunkDto = formato que conseguimos serializar em JSON
        var dto = _chunks.Select(c => new ChunkDto(c.Id, c.Text, c.Vector, c.Metadata)).ToList();
        
        // Serializa em JSON com formatação legível (WriteIndented=true)
        var json = JsonSerializer.Serialize(dto, _jsonSerializerOptions);
        
        // Escreve no arquivo
        File.WriteAllText(path, json, Encoding.UTF8);
        Console.WriteLine($"Banco salvo em: {path}");
    }

    // ────────────────────────────────────────────────────────────────────────────
    // Load: Carrega o banco de dados de um arquivo JSON
    // ────────────────────────────────────────────────────────────────────────────
    // PARA QUÊ: Recuperar dados salvos de uma execução anterior
    // COMO: Deserializa JSON em lista de chunks
    // 
    // VALIDAÇÃO: Verifica se cada vetor tem o tamanho correto (DIM=256)
    public void Load(string path)
    {
        // ETAPA 1: Lê arquivo JSON
        var json = File.ReadAllText(path, Encoding.UTF8);
        
        // ETAPA 2: Deserializa em ChunkDto
        var dto = JsonSerializer.Deserialize<List<ChunkDto>>(json) ?? new();

        // ETAPA 3: Limpa chunks atuais e recarrega
        _chunks.Clear();

        // ETAPA 4: Converte ChunkDto em Chunk e valida
        foreach (var c in dto)
        {
            // VALIDAÇÃO: O vetor deve ter exatamente DIM floats
            if (c.Vector is null || c.Vector.Length != _dim)
                throw new InvalidOperationException(
                    $"Chunk {c.Id}: vetor inválido (esperado DIM={_dim}, veio {c.Vector?.Length ?? 0})."
                );

            // Reconstrói o Chunk
            _chunks.Add(new Chunk(
                c.Id,
                c.Text,
                c.Vector,
                c.Metadata ?? []
            ));
        }
    }

    // ════════════════════════════════════════════════════════════════════════════
    // SEÇÃO: CHUNKING - Dividir documentos grandes em pedaços
    // ════════════════════════════════════════════════════════════════════════════
    
    // ────────────────────────────────────────────────────────────────────────────
    // ChunkText: Divide um texto longo em pedaços com sobreposição
    // ────────────────────────────────────────────────────────────────────────────
    // ENTRADA:
    // - text: Documento inteiro (pode ter 1000+ caracteres)
    // - maxChars: Tamanho máximo de cada chunk (ex: 220)
    // - overlapChars: Quantos caracteres sobrepor (ex: 60)
    // 
    // SAÍDA: Lista de chunks menores
    // 
    // EXEMPLO:
    // Texto: "Qdrant é um banco vetorial. RAG é importante. Chunking divide documentos."
    // maxChars=30, overlapChars=10
    // 
    // Resultado:
    // [0] "Qdrant é um banco vetorial."
    // [1] "vetorial. RAG é importante."
    // [2] "importante. Chunking divide documentos."
    // 
    // NOTAS:
    // - Quebra respeitando limites de palavras (não corta palavra no meio)
    // - Sobreposição garante que contexto não se perca na fronteira
    private static List<string> ChunkText(string text, int maxChars, int overlapChars)
    {
        // ETAPA 1: Normaliza espaços (remove \n\t extras)
        text = NormalizeSpaces(text);
        var chunks = new List<string>();

        int start = 0;
        // ETAPA 2: Loop enquanto há texto para processar
        while (start < text.Length)
        {
            // Calcula fim do chunk (pode ser antes de maxChars se cair no meio de palavra)
            int end = Math.Min(start + maxChars, text.Length);

            // Se não é o final do texto, tenta quebrar em limite de palavra
            if (end < text.Length)
            {
                // Encontra o último espaço antes de 'end'
                int lastSpace = text.LastIndexOf(' ', end - 1, end - start);
                
                // Se encontrou espaço e está longe do início, usa ele
                if (lastSpace > start + 40) 
                    end = lastSpace;
            }

            // Extrai chunk e remove espaços extras
            var chunk = text[start..end].Trim();
            if (chunk.Length > 0) 
                chunks.Add(chunk);

            // Se é o final do texto, para
            if (end == text.Length) 
                break;

            // ETAPA 3: Calcula novo ponto de partida com sobreposição
            start = Math.Max(0, end - overlapChars);

            // Garante que não começa no meio de palavra
            if(start > 0)
            {
                var nextSpace = text.IndexOf(' ', start);
                if (nextSpace < end)
                    start = nextSpace + 1;
            }
        }

        return chunks;
    }

    // ────────────────────────────────────────────────────────────────────────────
    // NormalizeSpaces: Remove espaços e quebras de linha extras
    // ────────────────────────────────────────────────────────────────────────────
    // ENTRADA: String com espaços múltiplos, \n, \t, etc.
    // SAÍDA: String com apenas espaços únicos entre palavras
    // 
    // EXEMPLO: "Olá   \n  mundo!" → "Olá mundo!"
    private static string NormalizeSpaces(string s)
    {
        var sb = new StringBuilder(s.Length);
        bool prevSpace = false;

        foreach (var ch in s)
        {
            // Identifica qualquer tipo de espaço em branco
            var isSpace = char.IsWhiteSpace(ch);
            
            if (isSpace)
            {
                // Se anterior não foi espaço, adiciona um único espaço
                if (!prevSpace) 
                    sb.Append(' ');
                prevSpace = true;
            }
            else
            {
                // Caractere normal, adiciona
                sb.Append(ch);
                prevSpace = false;
            }
        }

        // Remove espaços no início e fim
        return sb.ToString().Trim();
    }

    // ════════════════════════════════════════════════════════════════════════════
    // SEÇÃO: VETORIZAÇÃO - Converter texto em números
    // ════════════════════════════════════════════════════════════════════════════

    // ────────────────────────────────────────────────────────────────────────────
    // Cosine: Calcula similaridade do cosseno entre dois vetores
    // ────────────────────────────────────────────────────────────────────────────
    // FÓRMULA: cosine(A, B) = (A · B) / (||A|| × ||B||)
    // RESULTADO: Número entre 0 e 1, onde 1 = vetores idênticos
    // 
    // NOTA: Nossos vetores já são normalizados (||A|| = 1), então só precisamos do produto escalar!
    private static float Cosine(float[] a, float[] b)
    {
        // Produto escalar (dot product)
        // Soma a[0]*b[0] + a[1]*b[1] + ... + a[255]*b[255]
        float dot = 0f;
        for (int i = 0; i < a.Length; i++) 
            dot += a[i] * b[i];
        return dot;
    }

    // ────────────────────────────────────────────────────────────────────────────
    // Embed: Converte texto em vetor usando Word2Vec
    // ────────────────────────────────────────────────────────────────────────────
    // ENTRADA: Um texto (chunk ou pergunta)
    // SAÍDA: Array de embedding (tamanho = dim)
    // 
    // PROCESSO:
    // 1. Delega ao Word2Vec.EmbedText()
    // 2. Retorna a média dos embeddings das palavras conhecidas
    // 3. Vetor já vem normalizado (L2 norm = 1)
    private float[] Embed(string text, int dim)
    {
        // O Word2Vec cuida de tudo: tokenização, busca de palavras, média, normalização
        return _word2vec.EmbedText(text);
    }

    // ────────────────────────────────────────────────────────────────────────────
    // Tokenize: Separa texto em palavras (usada pelo TfIdfCalculator)
    // ────────────────────────────────────────────────────────────────────────────
    private static IEnumerable<string> Tokenize(string text)
    {
        // Remove pontuação e converte para minúsculas
        var sb = new StringBuilder(text.Length);
        foreach (var ch in text.ToLowerInvariant())
            // Mantém apenas letras e dígitos, substitui resto por espaço
            sb.Append(char.IsLetterOrDigit(ch) ? ch : ' ');

        // Divide por espaços e remove vazios
        return sb.ToString()
            .Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
    }

    // ────────────────────────────────────────────────────────────────────────────
    // StableHashToIndex: Transforma uma palavra em índice do vetor
    // ────────────────────────────────────────────────────────────────────────────
    // ENTRADA: Uma palavra (string)
    // SAÍDA: Índice entre 0 e 255 (para array de tamanho 256)
    // 
    // COMO FUNCIONA:
    // 1. Calcula hash SHA256 da palavra
    // 2. Pega os 4 primeiros bytes como integer
    // 3. Usa modulo 256 para garantir estar no intervalo [0, 255]
    // 
    // NOTA: Mesmo hash não é Machine Learning, é só uma forma de distribuir
    // palavras no espaço do vetor. Em produção, usar embeddings de modelo real!
    private static int StableHashToIndex(string token, int dim)
    {
        // ETAPA 1: Calcula hash SHA256 (gera bytes aleatórios baseado na palavra)
        var bytes = SHA256.HashData(Encoding.UTF8.GetBytes(token));
        
        // ETAPA 2: Pega os 4 primeiros bytes e converte em int
        int n = BitConverter.ToInt32(bytes, 0);
        
        // ETAPA 3: Garante que é positivo (int.MinValue é um case especial)
        n = n == int.MinValue ? 0 : Math.Abs(n);
        
        // ETAPA 4: Usa modulo para garantir intervalo [0, dim)
        // Exemplo: n=1000, dim=256 → 1000 % 256 = 232
        return n % dim;
    }
}
