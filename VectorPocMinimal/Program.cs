using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

// ============================================================================
// BANCO DE DADOS VETORIAL COM WORD2VEC
// ============================================================================
// Agora usamos Word2Vec em vez de TF-IDF para gerar embeddings!
// 
// ANTES (TF-IDF):
// - Pesa palavras por frequência inversa
// - Não aprende relações semânticas
// - Vetores são determinísticos (sempre iguais)
// 
// AGORA (Word2Vec Skip-gram com Negative Sampling):
// - Aprende representações semânticas de palavras
// - Palavras similares têm vetores próximos
// - Treinamento baseado em contexto
// - Muito mais poderoso para compreensão!
// ============================================================================

// Dimensão dos embeddings Word2Vec
// 100 é um bom valor equilibrado entre expressividade e performance
const int WORD2VEC_DIM = 100;

// Nome do arquivo donde armazenaremos o modelo Word2Vec treinado
const string WORD2VEC_FILE = "word2vec_model.json";

// Nome do arquivo de chunks (com embeddings Word2Vec)
const string FILE = "store_chunks.json";

// ============================================================================
// PARÂMETROS DO SISTEMA RAG
// ============================================================================
const int TOP_CHUNKS = 6;
const int MAX_CONTEXT_CHARS = 900;

// Instanciar o modelo Word2Vec
// Parametros:
// - embeddingDim: 100 (tamanho dos vetores)
// - minCount: 2 (ignora palavras que aparecem < 2 vezes)
// - windowSize: 5 (contexto de até 5 palavras em cada lado)
// - negativeSamples: 15 (usa 15 palavras aleatórias como contraste)
// - learningRate: 0.025 (taxa de aprendizagem inicial)
var word2vec = new Word2VecModel(
    embeddingDim: WORD2VEC_DIM,
    minCount: 2,
    windowSize: 5,
    negativeSamples: 15,
    learningRate: 0.025f
);

// Instanciar o VectorStore (será usado com Word2Vec em vez de TF-IDF)
var store = new VectorStore(WORD2VEC_DIM, word2vec);

// Verifica se já temos um banco salvo
if (File.Exists(FILE))
{
    // Se existe, carrega do arquivo (mais rápido!)
    store.Load(FILE);
    Console.WriteLine($"Carregado: {FILE} (chunks={store.Count})");
}
else
{
    // Se não existe, cria um novo banco com 3 documentos de exemplo
    
    // DOCUMENTO 1: Sobre Qdrant e RAG
    var docA = """
    Qdrant é um banco vetorial usado para busca por similaridade. Em sistemas de RAG,
    você transforma documentos em embeddings e salva no banco. Depois, ao receber uma pergunta,
    você gera o embedding da pergunta e busca os vetores mais próximos. É comum armazenar também metadados
    como categoria, fonte e docId. A escolha de chunking influencia muito a qualidade, porque chunks
    grandes demais trazem ruído e chunks pequenos demais perdem contexto.
    """;

    // DOCUMENTO 2: Sobre PostgreSQL e pgvector
    var docB = """
    PostgreSQL é um banco relacional muito popular. Ele suporta índices, transações e extensões.
    Para busca vetorial dentro do Postgres, existe a extensão pgvector, que permite salvar vetores e
    consultar por similaridade. Em alguns cenários, isso simplifica a arquitetura por manter dados e
    vetores no mesmo lugar, mas a performance e as opções de indexação variam de acordo com o caso.
    """;

    // DOCUMENTO 3: Receita de Pão de Queijo
    var docC = """
    Pão de queijo é uma receita tradicional brasileira, feita com polvilho, ovos, queijo e leite.
    A textura depende do tipo de queijo e do ponto da massa. Para congelar, modele as bolinhas e leve ao freezer.
    Depois, asse direto do congelador. O segredo é não exagerar no líquido para a massa não ficar mole.
    """;

    // ═════════════════════════════════════════════════════════════════════════════════
    // TREINAMENTO DO WORD2VEC
    // ═════════════════════════════════════════════════════════════════════════════════
    // Antes de adicionar documentos ao banco, PRECISAMOS treinar o Word2Vec!
    // O Word2Vec aprende embeddings das palavras analisando o contexto em que elas aparecem
    //
    // PROCESSO:
    // 1. BuildVocabulary: Escaneia todos os textos, conta frequências, cria mapping palavra↔id
    // 2. Train: Otimiza os embeddings usando Skip-gram com Negative Sampling
    //
    // RESULTADO: Palavras com significado similar terão embeddings próximos!
    Console.WriteLine("\n[Word2Vec] Preparando dados para treinamento...");
    var trainingTexts = new List<string> { docA, docB, docC };
    
    // ETAPA 1: Construir vocabulário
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
    // Agora o TF-IDF é recalculado com 2 documentos!
    // Palavras que aparecem em ambos recebem peso menor
    // Palavras exclusivas de docB recebem peso maior
    store.AddDocument("docB", "Introdução a PostgreSQL e pgvector", docB,
        new() { ["category"] = "db", ["lang"] = "pt" });

    // Adiciona docC ao banco
    // TF-IDF recalculado novamente com 3 documentos
    // Todos os vetores anteriores são re-calculados para manter consistência!
    store.AddDocument("docC", "Receita: Pão de queijo", docC,
        new() { ["category"] = "culinaria", ["lang"] = "pt" });

    // Salva o banco em arquivo JSON para não perder
    store.Save(FILE);
    Console.WriteLine($"Criado e salvo: {FILE} (chunks={store.Count})");
}

// -------------------- MINI-RAG --------------------

AskWithRag(
    question: "Explique rapidamente o que é RAG e por que chunking importa.",
    filter: new() { ["category"] = "ai" }
);

AskWithRag(
    question: "Como guardar vetores no PostgreSQL?",
    filter: new() { ["category"] = "db" }
);

AskWithRag(
    question: "Qual é o segredo para congelar pão de queijo sem dar errado?",
    filter: new() { ["category"] = "culinaria" }
);

// Exemplo sem filtro (mistura todos)
AskWithRag(
    question: "Como funciona busca por similaridade usando embeddings?",
    filter: null
);

void AskWithRag(string question, Dictionary<string, string>? filter)
{
    Console.WriteLine("\n====================================================");
    Console.WriteLine($"PERGUNTA: {question}");
    Console.WriteLine(filter is null ? "FILTRO: (nenhum)" : $"FILTRO: {FormatMeta(filter)}");

    // ETAPA 1: RETRIEVE (R em RAG)
    // Converte a pergunta em vetor usando TF-IDF e busca os TOP_CHUNKS mais similares
    // A similaridade é calculada usando cosseno entre vetores
    // Se houver filtro, só retorna chunks que combinam com o filtro (ex: category=ai)
    var retrieved = store.Search(question, TOP_CHUNKS, filter);

    // ETAPA 2: BUILD CONTEXT (montando contexto para o LLM)
    // Pega os chunks recuperados e monta um string legível para o LLM
    // Limita ao MAX_CONTEXT_CHARS para não enviar contexto muito grande (economiza $ com LLM)
    // Mantém citações de quais chunks foram usados (rastreabilidade)
    var ctx = Rag.BuildContext(retrieved, MAX_CONTEXT_CHARS);

    // ETAPA 3: MOSTRAR CONTEXTO (o que iria para o LLM)
    // Aqui você vê exatamente o que seria enviado para o modelo de linguagem
    // Em produção: você faria algo como:
    // var response = await openai.ChatCompletions.CreateAsync(
    //     messages: [{ role: "user", content: $"{question}\n\nContexto:\n{ctx.ContextText}" }]
    // );
    Console.WriteLine("\n--- CONTEXTO (o que iria para o LLM) ---");
    Console.WriteLine(ctx.ContextText);

    // Mostrar as citações (rastreamento de onde veio a informação)
    Console.WriteLine("\n--- CITACOES ---");
    foreach (var c in ctx.Citations)
        Console.WriteLine($"- {c}");

    // ETAPA 4: RESPOSTA SIMULADA (sem LLM real)
    // Em um sistema real, você teria uma resposta de verdade do LLM
    // Aqui só concatenamos os primeiros chunks para demonstração
    Console.WriteLine("\n--- RESPOSTA (SEM LLM, só demonstrativa) ---");
    Console.WriteLine(Rag.NaiveAnswer(retrieved));
}

static string FormatMeta(Dictionary<string, string> m) =>
    string.Join(", ", m.Select(kv => $"{kv.Key}={kv.Value}"));

// ------------------- RAG helpers -------------------

static class Rag
{
    public record RagContext(string ContextText, List<string> Citations);

    // Monta o contexto com cabeçalhos e evita estourar limite de chars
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
