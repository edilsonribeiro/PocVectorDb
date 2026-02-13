using System;
using System.Collections.Generic;
using System.Text;

// ════════════════════════════════════════════════════════════════════════════════
// WORD2VEC - SKIP-GRAM COM NEGATIVE SAMPLING (SGNS)
// ════════════════════════════════════════════════════════════════════════════════
//
// 📚 O QUE É WORD2VEC?
// ────────────────────────────────────────────────────────────────────────────────
// Word2Vec é um algoritmo de MACHINE LEARNING que aprende representações vetoriais
// de palavras (embeddings) a partir de texto, baseado no princípio:
//
//    💡 "Palavras que aparecem em contextos similares têm significados similares"
//
// EXEMPLO PRÁTICO:
//    Texto: "O gato comeu peixe" e "O cachorro comeu ração"
//    
//    Word2Vec aprende que:
//    - "gato" e "cachorro" são similares (ambos são sujeitos que comem)
//    - "comeu" aparece no mesmo contexto para ambos
//    - "peixe" e "ração" são alimentos (palavras de contexto similar)
//
//    RESULTADO (vetores aprendidos):
//    "gato"     → [0.8, 0.3, -0.5, 0.2, ...]  (100 números)
//    "cachorro" → [0.7, 0.4, -0.4, 0.3, ...]  ← vetores PRÓXIMOS!
//    "avião"    → [-0.2, 0.9, 0.7, -0.6, ...] ← vetor DISTANTE!
//
// ════════════════════════════════════════════════════════════════════════════════
// 🎯 ARQUITETURA: SKIP-GRAM
// ════════════════════════════════════════════════════════════════════════════════
//
// SKIP-GRAM = Dado uma palavra CENTRAL, prever palavras ao REDOR (contexto)
//
// EXEMPLO VISUAL:
//    Texto: "banco vetorial usado para busca"
//            ──────┬──────
//                  ▼
//           "vetorial" (palavra central)
//                  │
//         ┌────────┼────────┐
//         ▼        ▼        ▼
//      "banco"  "usado"  "para"
//    (ctx -1)   (ctx +1) (ctx +2)
//
// MODELO (simplificado):
//    INPUT: palavra central → EMBEDDING (W_in) → PREDIÇÃO de contexto
//
// ════════════════════════════════════════════════════════════════════════════════
// ⚡ NEGATIVE SAMPLING - POR QUE USAR?
// ════════════════════════════════════════════════════════════════════════════════
//
// ❌ SEM NEGATIVE SAMPLING (Softmax ingênuo):
//    Para cada par (palavra_central, palavra_contexto):
//      → Calcular softmax sobre TODO o vocabulário (10.000+ palavras)
//      → Complexidade: O(vocabulário) = MUITO LENTO! 🐌
//
// ✅ COM NEGATIVE SAMPLING:
//    Para cada par (palavra_central, palavra_contexto):
//      → 1 amostra POSITIVA:  (vetorial, banco)  label=1 (aumenta similaridade)
//      → k amostras NEGATIVAS: (vetorial, avião), (vetorial, azul), ...  label=0
//      → Complexidade: O(k) onde k=15 = RÁPIDO! 🚀
//
// ANALOGIA: Treinar um classificador binário:
//    - "Dado 'vetorial', a palavra 'banco' é contexto válido?" → SIM (label=1)
//    - "Dado 'vetorial', a palavra 'avião' é contexto válido?" → NÃO (label=0)
//    - "Dado 'vetorial', a palavra 'azul' é contexto válido?" → NÃO (label=0)
//
// ════════════════════════════════════════════════════════════════════════════════
// 🧠 APRENDIZAGEM (GRADIENT DESCENT)
// ════════════════════════════════════════════════════════════════════════════════
//
// MATRIZES DE EMBEDDINGS:
//    W_in:  Embeddings das palavras CENTRAIS   [vocabSize × embeddingDim]
//           └─> Este é o embedding FINAL que queremos! 🎯
//
//    W_out: Embeddings das palavras de CONTEXTO [vocabSize × embeddingDim]
//           └─> Usado apenas durante treinamento (auxiliar)
//
// OTIMIZAÇÃO:
//    Para cada par (palavra_central, palavra_contexto, label):
//      1. Forward:  pred = sigmoid(dot(W_in[centro], W_out[contexto]))
//      2. Loss:     loss = -[label×log(pred) + (1-label)×log(1-pred)]
//      3. Gradient: grad = pred - label
//      4. Update:   W_in  -= lr × grad × W_out
//                   W_out -= lr × grad × W_in
//
// ════════════════════════════════════════════════════════════════════════════════
// 📊 RESULTADO FINAL
// ════════════════════════════════════════════════════════════════════════════════
//
// Após treinamento, cada palavra tem um vetor (embedding) de 100 números:
//
//    GetWordVector("banco")    → [0.12, -0.34, 0.56, ..., 0.78]
//    GetWordVector("database") → [0.15, -0.31, 0.59, ..., 0.81] ← SIMILARES!
//    GetWordVector("pão")      → [-0.67, 0.23, -0.12, ..., 0.45] ← DIFERENTE!
//
// Esses vetores são usados para:
//    ✅ Busca semântica (encontrar textos similares por significado)
//    ✅ Recomendação (sugerir documentos relacionados)
//    ✅ Classificação (agrupar textos por tópico)
//    ✅ RAG (Retrieval Augmented Generation)
//
// ════════════════════════════════════════════════════════════════════════════════

class Word2VecModel
{
    // ════════════════════════════════════════════════════════════════════════════
    // CONFIGURAÇÃO E PARÂMETROS
    // ════════════════════════════════════════════════════════════════════════════

    public int EmbeddingDim { get; private set; }
    public int VocabSize { get; private set; }
    public int MinCount { get; private set; }
    public int WindowSize { get; private set; }
    public int NegativeSamples { get; private set; }
    public float LearningRate { get; set; }

    // ════════════════════════════════════════════════════════════════════════════
    // VOCABULÁRIO - Mapeamento palavra <-> id
    // ════════════════════════════════════════════════════════════════════════════

    // word2id: dicionário "palavra" → "id único"
    // Exemplo: {"gato": 0, "cachorro": 1, "rag": 2}
    private Dictionary<string, int> word2id = [];

    // id2word: mapeamento inverso "id" → "palavra"
    // Exemplo: {0: "gato", 1: "cachorro", 2: "rag"}
    private Dictionary<int, string> id2word = [];

    // wordFreq: conta quantas vezes cada palavra aparece no corpus
    // Usado para:
    // 1) Filtrar palavras raras (frequência < minCount)
    // 2) Construir distribuição de negative sampling (freq^0.75)
    private Dictionary<string, int> wordFreq = [];

    // ════════════════════════════════════════════════════════════════════════════
    // EMBEDDINGS - As matrizes que aprendemos
    // ════════════════════════════════════════════════════════════════════════════

    // W_in: embeddings das palavras centrais
    // Dimensão: [vocabSize, embeddingDim]
    // W_in[wordId] = array de embeddingDim floats
    // Isso é o que REALMENTE queremos - é o embedding final da palavra
    private float[][]? W_in;

    // W_out: embeddings das palavras de contexto (para treinamento)
    // Dimensão: [vocabSize, embeddingDim]
    // W_out[wordId] = array de embeddingDim floats
    // Usamos apenas durante treinamento para calcular gradientes
    // (alguns modelos descartam W_out após treinamento)
    private float[][]? W_out;

    // ════════════════════════════════════════════════════════════════════════════
    // NEGATIVE SAMPLING - Distribuição de amostragem
    // ════════════════════════════════════════════════════════════════════════════

    // samplingPool: lista de word IDs para negative sampling
    // Cada ID aparece múltiplas vezes na lista, proporcional a (frequência^0.75)
    // Mais palavras frequentes aparecem mais vezes
    // Quando sorteamos, temos maior probabilidade de escolher palavras frequentes
    private List<int> samplingPool = [];

    // random: gerador de números aleatórios
    private Random random = new Random(42);

    // ════════════════════════════════════════════════════════════════════════════
    // CONSTRUTOR
    // ════════════════════════════════════════════════════════════════════════════

    public Word2VecModel(
        int embeddingDim = 100,
        int minCount = 2,
        int windowSize = 5,
        int negativeSamples = 15,
        float learningRate = 0.025f)
    {
        this.EmbeddingDim = embeddingDim;
        this.MinCount = minCount;
        this.WindowSize = windowSize;
        this.NegativeSamples = negativeSamples;
        this.LearningRate = learningRate;
    }

    // ════════════════════════════════════════════════════════════════════════════
    // ETAPA 1: CONSTRUÇÃO DO VOCABULÁRIO
    // ════════════════════════════════════════════════════════════════════════════

    // ────────────────────────────────────────────────────────────────────────────
    // BuildVocabulary: Lê o corpus e cria word2id, id2word, wordFreq
    // ────────────────────────────────────────────────────────────────────────────
    // ENTRADA: Lista de textos (ex: chunks de documentos)
    // SAÍDA: Vocabulário construído, W_in e W_out inicializados
    //
    // LÓGICA:
    // 1. Tokeniza cada texto em palavras
    // 2. Conta frequência de cada palavra
    // 3. Remove palavras raras (freq < minCount)
    // 4. Cria mapeamento bidirecional word <-> id
    // 5. Inicializa matrizes de embedding W_in e W_out
    public void BuildVocabulary(List<string> texts)
    {
        Console.WriteLine("[Word2Vec] Construindo vocabulário...");

        // ETAPA 1.1: Contar frequência de palavras
        wordFreq.Clear();
        int totalWords = 0;

        foreach (var text in texts)
        {
            var tokens = Tokenize(text);
            foreach (var token in tokens)
            {
                if (!wordFreq.ContainsKey(token))
                    wordFreq[token] = 0;
                wordFreq[token]++;
                totalWords++;
            }
        }

        Console.WriteLine($"[Word2Vec] Total de palavras no corpus: {totalWords}");
        Console.WriteLine($"[Word2Vec] Palavras únicas (antes de filtro): {wordFreq.Count}");

        // ETAPA 1.2: Filtrar palavras raras (frequência < minCount)
        var frequentWords = new List<string>();
        foreach (var (word, freq) in wordFreq)
        {
            if (freq >= MinCount)
            {
                frequentWords.Add(word);
            }
        }

        Console.WriteLine($"[Word2Vec] Palavras únicas (após filtro minCount={MinCount}): {frequentWords.Count}");

        // ETAPA 1.3: Criar mapeamento word <-> id
        word2id.Clear();
        id2word.Clear();

        for (int i = 0; i < frequentWords.Count; i++)
        {
            var word = frequentWords[i];
            word2id[word] = i;
            id2word[i] = word;
        }

        VocabSize = frequentWords.Count;
        Console.WriteLine($"[Word2Vec] Tamanho do vocabulário: {VocabSize}");

        // ETAPA 1.4: Inicializar matrizes W_in e W_out
        InitializeEmbeddings();

        // ETAPA 1.5: Construir sampling pool para negative sampling
        BuildSamplingPool();

        Console.WriteLine("[Word2Vec] Vocabulário construído com sucesso!");
    }

    // ────────────────────────────────────────────────────────────────────────────
    // Tokenize: Converte texto em lista de palavras (tokens)
    // ────────────────────────────────────────────────────────────────────────────
    // ENTRADA: Um texto (string)
    // SAÍDA: Lista de palavras em minúscula, apenas alfanumérico
    //
    // EXEMPLO: "Olá, RAG é importante!" → ["olá", "rag", "é", "importante"]
    private List<string> Tokenize(string text)
    {
        var tokens = new List<string>();
        var sb = new StringBuilder();

        foreach (var ch in text.ToLowerInvariant())
        {
            if (char.IsLetterOrDigit(ch))
            {
                // Caracterista normal, adiciona ao token atual
                sb.Append(ch);
            }
            else
            {
                // Separador (espaço, pontuação, etc.)
                if (sb.Length > 0)
                {
                    tokens.Add(sb.ToString());
                    sb.Clear();
                }
            }
        }

        // Não esquecer da última palavra!
        if (sb.Length > 0)
        {
            tokens.Add(sb.ToString());
        }

        return tokens;
    }

    // ────────────────────────────────────────────────────────────────────────────
    // InitializeEmbeddings: Cria W_in e W_out com valores aleatórios
    // ────────────────────────────────────────────────────────────────────────────
    // LÓGICA:
    // - W_in: valores pequenos aleatórios (-0.5 até 0.5) / embeddingDim
    //   Isso ajuda a quebrar simetria no início do treinamento
    // - W_out: zeros (pode ser iniciado aleatoriamente também, mas zeros funcionam bem)
    private void InitializeEmbeddings()
    {
        Console.WriteLine($"[Word2Vec] Inicializando embeddings ({VocabSize}x{EmbeddingDim})...");

        // Criar W_in com valores aleatórios pequenos
        W_in = new float[VocabSize][];
        for (int i = 0; i < VocabSize; i++)
        {
            W_in[i] = new float[EmbeddingDim];
            for (int j = 0; j < EmbeddingDim; j++)
            {
                // Inicialização Xavier: valor entre -0.5 e 0.5, dividido por sqrt(embeddingDim)
                // Isso mantém a magnitude dos vetores pequena e constante
                W_in[i][j] = ((float)random.NextDouble() - 0.5f) / EmbeddingDim;
            }
        }

        // Criar W_out com zeros
        W_out = new float[VocabSize][];
        for (int i = 0; i < VocabSize; i++)
        {
            W_out[i] = new float[EmbeddingDim];
            // Deixa zerados (gradientes vão atualizando)
        }
    }

    // ────────────────────────────────────────────────────────────────────────────
    // BuildSamplingPool: Constrói distribuição para negative sampling
    // ────────────────────────────────────────────────────────────────────────────
    // OBJETIVO: Cada vez que fazemos negative sampling, queremos sortear palavras
    //           com probabilidade proporcional a frequência^0.75
    //
    // COMO FUNCIONA:
    // - Palavras muito frequentes (como "o", "de") aparecem muitas vezes no pool
    // - Palavras menos frequentes (como "rag", "embeddings") aparecem menos
    // - Quando sorteamos, naturalmente conseguimos essa distribuição
    //
    // EXEMPLO:
    // Corpus: "gato gato cachorro"
    // freq["gato"] = 2, freq["cachorro"] = 1
    // freq^0.75: gato → 2^0.75 ≈ 1.68, cachorro → 1^0.75 = 1
    // Pool: [id_gato, id_gato, id_cachorro] (aproximadamente)
    // Quando sorteamos, gato tem ~63% de chance, cachorro tem ~37%
    private void BuildSamplingPool()
    {
        Console.WriteLine("[Word2Vec] Construindo pool de negative sampling...");

        samplingPool.Clear();

        // Expoente de frequência (especificação do Word2Vec original)
        const float FREQ_EXPONENT = 0.75f;

        foreach (var (word, freq) in wordFreq)
        {
            // Só incluir palavras no vocabulário final (que passaram em minCount)
            if (!word2id.ContainsKey(word))
                continue;

            int wordId = word2id[word];

            // Calcula freq^0.75
            // float freqPow = (float)Math.Pow(freq, FREQ_EXPONENT);
            // Simplificado:
            float freqPow = (float)Math.Pow(freq, FREQ_EXPONENT);

            // Adiciona wordId ao pool um número de vezes proporcional a freqPow
            // Usa (int) para truncar (aproximação discreta da distribuição)
            int count = Math.Max(1, (int)freqPow);

            for (int i = 0; i < count; i++)
            {
                samplingPool.Add(wordId);
            }
        }

        Console.WriteLine($"[Word2Vec] Pool de sampling construído: {samplingPool.Count} entradas");
    }

    // ════════════════════════════════════════════════════════════════════════════
    // ETAPA 2: GERAÇÃO DE PARES SKIP-GRAM
    // ════════════════════════════════════════════════════════════════════════════

    // ────────────────────────────────────────────────────────────────────────────
    // GenerateSkipgramPairs: Cria pares (palavra central, contexto)
    // ────────────────────────────────────────────────────────────────────────────
    // ENTRADA: Textos do corpus
    // SAÍDA: Lista de pares (centerWordId, contextWordId)
    //
    // SKIP-GRAM BÁSICO:
    // Para cada palavra no texto:
    //   - Define como "palavra central"
    //   - Cria pares com palavras ao seu redor (dentro da janela)
    //   - Tamanho da janela: aleatório entre 1 e windowSize
    //
    // EXEMPLO com windowSize=2:
    // Texto: [gato, comeu, peixe, pequeno]
    // Índices: [0, 1, 2, 3]
    //
    // Janela para "comeu" (idx=1):
    //   - Tamanho aleatório: digamos 1
    //   - Contexto: [gato (idx=0), peixe (idx=2)]
    //   - Pares: (1, 0), (1, 2)
    //
    // Janela para "peixe" (idx=2):
    //   - Tamanho aleatório: digamos 2
    //   - Contexto: [comeu (idx=1), pequeno (idx=3), "fora do texto"]
    //   - Pares: (2, 1), (2, 3)
    public List<(int centerWordId, int contextWordId)> GenerateSkipgramPairs(List<string> texts)
    {
        Console.WriteLine("[Word2Vec] Gerando pares Skip-gram...");

        var pairs = new List<(int, int)>();

        foreach (var text in texts)
        {
            var tokens = Tokenize(text);

            // Converter tokens em word IDs (ignorar palavras desconhecidas)
            var wordIds = new List<int>();
            foreach (var token in tokens)
            {
                if (word2id.ContainsKey(token))
                {
                    wordIds.Add(word2id[token]);
                }
            }

            // Gerar pares para cada posição
            for (int i = 0; i < wordIds.Count; i++)
            {
                int centerWordId = wordIds[i];

                // Janela dinâmica: tamanho aleatório entre 1 e windowSize
                // Isto adiciona variabilidade ao treinamento
                int windowLeft = random.Next(1, WindowSize + 1);
                int windowRight = random.Next(1, WindowSize + 1);

                // Contexto à esquerda
                int leftStart = Math.Max(0, i - windowLeft);
                for (int j = leftStart; j < i; j++)
                {
                    pairs.Add((centerWordId, wordIds[j]));
                }

                // Contexto à direita
                int rightEnd = Math.Min(wordIds.Count - 1, i + windowRight);
                for (int j = i + 1; j <= rightEnd; j++)
                {
                    pairs.Add((centerWordId, wordIds[j]));
                }
            }
        }

        Console.WriteLine($"[Word2Vec] Total de pares gerados: {pairs.Count}");
        return pairs;
    }

    // ════════════════════════════════════════════════════════════════════════════
    // ETAPA 3: NEGATIVE SAMPLING
    // ════════════════════════════════════════════════════════════════════════════

    // ────────────────────────────────────────────────────────────────────────────
    // SampleNegative: Sorteia uma palavra negativa para contraste
    // ────────────────────────────────────────────────────────────────────────────
    // ENTRADA: Word ID da palavra positiva (para evitar sorteá-la novamente)
    // SAÍDA: Word ID de uma palavra negativa aleatória
    //
    // NEGATIVE SAMPLING é a chave da eficiência do Word2Vec!
    // Em vez de computar softmax sobre todo o vocabulário (expensive),
    // selecionamos apenas k palavras aleatórias como "negativas"
    // e otimizamos contra elas.
    //
    // ANALOGIA:
    // Imagine treinar um classificador:
    // "Dado 'gato' como palavra central, 'felino' é contexto (label=1)?"
    // "Dado 'gato' como palavra central, 'azul' é contexto (label=0)?"
    // "Dado 'gato' como palavra central, 'rato' é contexto (label=0)?"
    private int SampleNegative(int positiveWordId)
    {
        while (true)
        {
            // Sorteia uma posição aleatória no samplingPool
            int idx = random.Next(samplingPool.Count);
            int negativeId = samplingPool[idx];

            // Garante que não selecionou a palavra positiva como negativa
            if (negativeId != positiveWordId)
            {
                return negativeId;
            }

            // Caso raro: se sortear positivo, tenta novamente
        }
    }

    // ════════════════════════════════════════════════════════════════════════════
    // ETAPA 4: FUNÇÕES MATEMÁTICAS
    // ════════════════════════════════════════════════════════════════════════════

    // ────────────────────────────────────────────────────────────────────────────
    // DotProduct: Calcula produto escalar entre dois vetores
    // ────────────────────────────────────────────────────────────────────────────
    // FÓRMULA: dot(u, v) = u[0]*v[0] + u[1]*v[1] + ... + u[n-1]*v[n-1]
    // RESULTADO: Um número float que mede "alinhamento" dos vetores
    //
    // INTERPRETAÇÃO:
    // - Positivo: vetores apontam em direção similar
    // - Zero: ortogonais (perpendiculares)
    // - Negativo: apontam em direções opostas
    private float DotProduct(float[] u, float[] v)
    {
        float dot = 0f;
        for (int i = 0; i < u.Length; i++)
        {
            dot += u[i] * v[i];
        }
        return dot;
    }

    // ────────────────────────────────────────────────────────────────────────────
    // Sigmoid: Função de ativação logística (com proteção contra overflow)
    // ────────────────────────────────────────────────────────────────────────────
    // FÓRMULA: sigmoid(x) = 1 / (1 + e^(-x))
    // RESULTADO: Valor entre 0 e 1
    //
    // INTERPRETAÇÃO:
    // - sigmoid(0) = 0.5 (incerto)
    // - sigmoid(x >> 0) ≈ 1 (confiante que sim)
    // - sigmoid(x << 0) ≈ 0 (confiante que não)
    //
    // PROTEÇÃO:
    // e^(-x) pode causar overflow para x muito negativo ou underflow para x muito positivo
    // Logo, usamos:
    // - Se x >= 0: sigmoid(x) = 1 / (1 + e^(-x))
    // - Se x < 0: sigmoid(x) = e^x / (1 + e^x)  [matematicamente equivalente, mais estável]
    private float Sigmoid(float x)
    {
        // Proteção contra overflow
        if (x >= 0)
        {
            // Para x grande, e^(-x) ≈ 0, então sigmoid ≈ 1
            float expNegX = (float)Math.Exp(-x);
            return 1f / (1f + expNegX);
        }
        else
        {
            // Para x pequeno, usamos equivalência matemática mais estável
            float expX = (float)Math.Exp(x);
            return expX / (1f + expX);
        }
    }

    // ════════════════════════════════════════════════════════════════════════════
    // ETAPA 5: TREINAMENTO COM NEGATIVE SAMPLING (SGNS)
    // ════════════════════════════════════════════════════════════════════════════

    // ────────────────────────────────────────────────────────────────────────────
    // Train: Treinamento do modelo Skip-gram com Negative Sampling
    // ────────────────────────────────────────────────────────────────────────────
    // ENTRADA: Lista de textos de treinamento
    // SAÍDA: Modelos W_in e W_out atualizados
    //
    // ALGORITMO:
    // 1. Gerar pares Skip-gram
    // 2. Para cada epoch:
    //    3. Para cada par (w, c):
    //       - Atualizar com o par positivo (w, c, label=1)
    //       - Amostrar k negativos e atualizar (w, neg_i, label=0) para cada
    //       - Usar descida de gradiente para atualizar W_in e W_out
    //    4. Reduzir learning rate
    public void Train(List<string> texts, int epochs = 5)
    {
        Console.WriteLine($"\n[Word2Vec] Iniciando treinamento ({epochs} epochs)...");

        // Gerar pares Skip-gram uma vez
        var pairs = GenerateSkipgramPairs(texts);

        if (pairs.Count == 0)
        {
            Console.WriteLine("[Word2Vec] AVISO: Nenhum par gerado! Vocabulário vazio?");
            return;
        }

        float initialLearningRate = LearningRate;

        for (int epoch = 0; epoch < epochs; epoch++)
        {
            // Annealing de learning rate: reduz gradualmente
            // Começa com LR alto (exploração), termina com LR baixo (refinamento)
            float lr = initialLearningRate * (1f - (float)epoch / epochs);
            LearningRate = lr;

            Console.WriteLine($"\n[Word2Vec] Epoch {epoch + 1}/{epochs} - LR={LearningRate:F6}");

            // Embaralhar pares para cada epoch (bom para SGD)
            ShufflePairs(pairs);

            // Processar cada par
            for (int pairIdx = 0; pairIdx < pairs.Count; pairIdx++)
            {
                var (centerWordId, contextWordId) = pairs[pairIdx];

                // Atualizar com par POSITIVO
                TrainPair(centerWordId, contextWordId, 1f, LearningRate);

                // Atualizar com pares NEGATIVOS
                for (int neg = 0; neg < NegativeSamples; neg++)
                {
                    int negativeWordId = SampleNegative(contextWordId);
                    TrainPair(centerWordId, negativeWordId, 0f, LearningRate);
                }

                // Progress
                if ((pairIdx + 1) % 10000 == 0)
                {
                    Console.WriteLine($"  [Word2Vec] Processados {pairIdx + 1}/{pairs.Count} pares");
                }
            }

            Console.WriteLine($"[Word2Vec] Epoch {epoch + 1} concluída!");
        }

        Console.WriteLine("\n[Word2Vec] Treinamento finalizado!");
    }

    // ────────────────────────────────────────────────────────────────────────────
    // TrainPair: Atualiza W_in e W_out para um par (w, c, label)
    // ────────────────────────────────────────────────────────────────────────────
    // MODELO LOGÍSTICO:
    // P(label=1 | w, c) = sigmoid(dot(W_in[w], W_out[c]))
    //
    // LOSS (binary cross-entropy):
    // loss = -[label * log(pred) + (1-label) * log(1-pred)]
    //
    // GRADIENTE (derivada do loss):
    // grad = pred - label
    //
    // ATUALIZAÇÃO:
    // W_in[w]  -= lr * grad * W_out[c]
    // W_out[c] -= lr * grad * W_in_old[w]
    //
    // INTUIÇÃO:
    // - Se pred > label (confiante demais), reduzir similaridade
    // - Se pred < label (não confiante), aumentar similaridade
    // - Ajuste proporcional ao vetor da outra palavra
    private void TrainPair(int centerWordId, int contextWordId, float label, float lr)
    {
        // PASSO 1: Forward pass - calcular predição
        float score = DotProduct(W_in[centerWordId], W_out[contextWordId]);
        float pred = Sigmoid(score);

        // PASSO 2: Calcular gradiente
        float grad = pred - label;

        // PASSO 3: Salvar W_in[centerWordId] antes de atualizar
        // (necessário porque W_out também usa este vetor)
        var W_in_old = new float[EmbeddingDim];
        Array.Copy(W_in[centerWordId], W_in_old, EmbeddingDim);

        // PASSO 4: Atualizar W_in[centerWordId]
        // Descida de gradiente: W -= lr * grad * dW
        // dW/W_in[w] = grad * W_out[c]
        for (int i = 0; i < EmbeddingDim; i++)
        {
            W_in[centerWordId][i] -= lr * grad * W_out[contextWordId][i];
        }

        // PASSO 5: Atualizar W_out[contextWordId]
        // dW/W_out[c] = grad * W_in[w]
        for (int i = 0; i < EmbeddingDim; i++)
        {
            W_out[contextWordId][i] -= lr * grad * W_in_old[i];
        }
    }

    // ────────────────────────────────────────────────────────────────────────────
    // ShufflePairs: Embaralha lista de pares (bom para SGD)
    // ────────────────────────────────────────────────────────────────────────────
    private void ShufflePairs(List<(int, int)> pairs)
    {
        for (int i = pairs.Count - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            // Swap
            var temp = pairs[i];
            pairs[i] = pairs[j];
            pairs[j] = temp;
        }
    }

    // ════════════════════════════════════════════════════════════════════════════
    // ETAPA 6: MÉTODOS DE USO FINAL
    // ════════════════════════════════════════════════════════════════════════════

    // ────────────────────────────────────────────────────────────────────────────
    // GetWordVector: Retorna embedding de uma palavra
    // ────────────────────────────────────────────────────────────────────────────
    // ENTRADA: Uma palavra (string)
    // SAÍDA: Array de embedding (ou null se palavra desconhecida)
    //
    // RETORNA: W_in (o embedding da palavra central)
    // W_out é descartado (era apenas para treinamento)
    public float[]? GetWordVector(string word)
    {
        string lowercaseWord = word.ToLowerInvariant();

        if (!word2id.ContainsKey(lowercaseWord))
        {
            return null;  // Palavra desconhecida
        }

        int wordId = word2id[lowercaseWord];
        return W_in[wordId];
    }

    // ────────────────────────────────────────────────────────────────────────────
    // EmbedText: Converte um texto inteiro em um vetor (agregando palavras)
    // ────────────────────────────────────────────────────────────────────────────
    // ENTRADA: Um texto (string)
    // SAÍDA: Array de embedding do texto (média dos vetores das palavras)
    //
    // LÓGICA:
    // 1. Tokenizar texto
    // 2. Para cada palavra conhecida, pegar seu embedding
    // 3. Calcular a MÉDIA desses embeddings
    // 4. Normalizar (opcional)
    //
    // RESULTADO: Um vetor que representa o texto inteiro
    // Este é o vetor que será usado na busca vetorial!
    public float[] EmbedText(string text)
    {
        var tokens = Tokenize(text);

        // Coletar embeddings de palavras conhecidas
        var embeddings = new List<float[]>();
        foreach (var token in tokens)
        {
            var vec = GetWordVector(token);
            if (vec != null)
            {
                embeddings.Add(vec);
            }
        }

        if (embeddings.Count == 0)
        {
            // Texto não tem palavras conhecidas
            // Retorna vetor zero como fallback
            return new float[EmbeddingDim];
        }

        // Calcular média dos embeddings
        var result = new float[EmbeddingDim];

        foreach (var embedding in embeddings)
        {
            for (int i = 0; i < EmbeddingDim; i++)
            {
                result[i] += embedding[i];
            }
        }

        // Dividir pela quantidade para obter média
        for (int i = 0; i < EmbeddingDim; i++)
        {
            result[i] /= embeddings.Count;
        }

        // Normalizar L2 (deixar com magnitude 1)
        NormalizeL2(result);

        return result;
    }

    // ────────────────────────────────────────────────────────────────────────────
    // NormalizeL2: Normaliza um vetor para ter magnitude 1
    // ────────────────────────────────────────────────────────────────────────────
    // FÓRMULA: v_normalized[i] = v[i] / ||v||
    // onde ||v|| = sqrt(sum(v[i]^2))
    //
    // RESULTADO: Vetor aponta na mesma direção, mas tem magnitude 1
    // Isto torna a similaridade do cosseno = produto escalar
    private void NormalizeL2(float[] vector)
    {
        // Calcular norma L2: sqrt(sum(v^2))
        float norm = 0f;
        for (int i = 0; i < vector.Length; i++)
        {
            norm += vector[i] * vector[i];
        }

        norm = (float)Math.Sqrt(norm);

        if (norm == 0f)
        {
            return;  // Vetor é zero, não fazer nada
        }

        // Dividir por norma
        for (int i = 0; i < vector.Length; i++)
        {
            vector[i] /= norm;
        }
    }

    // ────────────────────────────────────────────────────────────────────────────
    // GetVocabularySize: Retorna o tamanho do vocabulário treinado
    // ────────────────────────────────────────────────────────────────────────────
    // SAÍDA: Número de palavras únicas no vocabulário
    public int GetVocabularySize()
    {
        return VocabSize;
    }

    // ────────────────────────────────────────────────────────────────────────────
    // GetMostSimilarWords: Encontra palavras semanticamente similares
    // ────────────────────────────────────────────────────────────────────────────
    // ENTRADA: Uma palavra e número de resultados desejados
    // SAÍDA: Lista de (palavra, similaridade) ordenada por similaridade
    //
    // LÓGICA:
    // 1. Pegar vetor da palavra
    // 2. Calcular similaridade com todos os outros vetores (cosseno)
    // 3. Ordenar e retornar top-k
    public List<(string word, float similarity)> GetMostSimilarWords(string word, int topK = 10)
    {
        var vec = GetWordVector(word);
        if (vec == null)
        {
            return new List<(string, float)>();
        }

        // Normalizar (para que cosseno = dot product)
        NormalizeL2(vec);

        var similarities = new List<(string, float)>();

        // Comparar com todos os outros vetores
        foreach (var (otherWord, wordId) in word2id)
        {
            if (otherWord == word)
            {
                continue;  // Pular a própria palavra
            }

            float sim = DotProduct(vec, W_in[wordId]);
            similarities.Add((otherWord, sim));
        }

        // Ordenar por similaridade (decrescente)
        similarities.Sort((a, b) => b.Item2.CompareTo(a.Item2));

        // Retornar top-k
        return similarities.Take(topK).ToList();
    }
}
