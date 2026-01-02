using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

// ============================================================================
// BANCO DE DADOS VETORIAL - EXEMPLO DIDÁTICO
// ============================================================================
// Este exemplo ensina os conceitos fundamentais de bancos de dados vetoriais:
// 1. EMBEDDING: Converter texto em números (vetor)
// 2. TF-IDF: Pesar palavras importantes vs. palavras comuns
// 3. CHUNKING: Dividir documentos grandes em pedaços menores
// 4. SIMILARIDADE: Comparar vetores usando cosseno
// 5. RAG: Recuperar contexto relevante para um LLM responder melhor
// ============================================================================

// Dimensão do vetor: quantos números representam cada texto
// 256 significa que cada texto será convertido em um array de 256 números
const int DIM = 256;

// Nome do arquivo onde armazenaremos os embeddings (pré-processados)
// Assim não precisamos recalcular tudo toda vez que rodar a aplicação
const string FILE = "store_chunks.json";

// ============================================================================
// PARÂMETROS DO SISTEMA RAG (Retrieval-Augmented Generation)
// ============================================================================
// RAG = Buscar contexto relevante + enviar para LLM responder melhor
// Sem RAG: LLM responde só com conhecimento de treinamento
// Com RAG: LLM responde com informação atualizada do seu banco de dados

// Quantos pedaços (chunks) recuperar quando há uma pergunta
// Quanto maior, mais contexto; quanto menor, mais rápido e menos custo
const int TOP_CHUNKS = 6;

// Tamanho máximo de contexto a enviar para o LLM (em caracteres)
// Previne que o contexto fique muito grande e caro
const int MAX_CONTEXT_CHARS = 900;

// Instanciar o banco de dados vetorial com dimensão 256
// DIM deve ser o mesmo sempre, pois todos os vetores terão 256 números
var store = new VectorStore(DIM);

// Verifica se já temos um banco salvo (para não recalcular tudo)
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

    // Adiciona docA ao banco vetorial
    // O banco vai:
    // 1. Dividir o texto em chunks (pedaços)
    // 2. Converter cada chunk em um vetor de 256 números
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
// CLASSE TfIdfCalculator - Cálculo de TF-IDF para pesar palavras
// ================================================================================
// TF-IDF = Term Frequency × Inverse Document Frequency
// OBJETIVO: Dar mais peso a palavras RARAS e RELEVANTES, menos peso a palavras comuns
//
// EXEMPLO:
// - Palavra "o": Aparece em TODOS os documentos → IDF baixo → peso baixo
// - Palavra "RAG": Aparece só em 1 doc → IDF alto → peso alto
//
// Isso melhora MUITO a qualidade das buscas vetoriais!

class TfIdfCalculator
{
    // Dicionário: palavra → em quantos documentos aparece
    // Usado para calcular IDF (Inverse Document Frequency)
    private readonly Dictionary<string, int> _docFrequency = [];
    
    // Total de documentos únicos no banco
    // Necessário para calcular IDF: log(totalDocs / docsComAPalavra)
    private readonly int _totalDocs;

    // ────────────────────────────────────────────────────────────────────────────
    // CONSTRUTOR: Prepara o TF-IDF analisando todos os documentos
    // ────────────────────────────────────────────────────────────────────────────
    // ENTRADA: Lista de chunks já adicionados ao banco
    // LÓGICA:
    // 1. Conta quantos documentos diferentes existem
    // 2. Para cada documento, tokeniza (separa em palavras)
    // 3. Conta em quantos documentos cada palavra aparece
    // Resultado: _docFrequency com frequência de documentos para cada palavra
    public TfIdfCalculator(List<Chunk> chunks)
    {
        // Conta quantos documentos únicos existem
        // Cada chunk tem um "docId" no metadata, agrupamos por docId
        _totalDocs = chunks.Select(c => c.Metadata.GetValueOrDefault("docId", "")).Distinct().Count();

        // Contar em quantos documentos DIFERENTES cada palavra aparece
        // Nota: usa HashSet para não contar a mesma palavra 2× no mesmo documento
        foreach (var chunk in chunks)
        {
            var docId = chunk.Metadata.GetValueOrDefault("docId", "");
            
            // Tokeniza: converte o texto em lista de palavras (sem duplicatas)
            var tokens = new HashSet<string>(Tokenize(chunk.Text));

            // Incrementa a frequência de documentos para cada palavra deste documento
            foreach (var token in tokens)
            {
                if (!_docFrequency.ContainsKey(token))
                    _docFrequency[token] = 0;
                
                _docFrequency[token]++;
            }
        }
    }

    // ────────────────────────────────────────────────────────────────────────────
    // CalculateTfIdf: Calcula peso TF-IDF para cada palavra de um texto
    // ────────────────────────────────────────────────────────────────────────────
    // ENTRADA: Um texto (pergunta ou chunk)
    // SAÍDA: Dicionário { palavra → peso TF-IDF }
    // FÓRMULA: TF-IDF = (frequência na texto / total de palavras no texto) × log(total docs / docs com palavra)
    public Dictionary<string, float> CalculateTfIdf(string text)
    {
        // Tokeniza o texto (separa em palavras)
        var tokens = Tokenize(text).ToList();
        var result = new Dictionary<string, float>();

        // ETAPA 1: Calcular TF (Term Frequency)
        // TF = com quantas frequência a palavra aparece NESTE texto
        var tf = new Dictionary<string, int>();
        foreach (var token in tokens)
        {
            if (!tf.ContainsKey(token)) tf[token] = 0;
            tf[token]++;
        }

        // ETAPA 2: Calcular TF-IDF
        // Para cada palavra no texto, calcula seu peso final
        foreach (var (token, count) in tf)
        {
            // PASSO A: TF (Term Frequency) = frequência relativa da palavra NESTE texto
            // count = quantas vezes apareceu
            // tokens.Count = total de palavras no texto
            // Resultado: número entre 0 e 1
            // Exemplo: se "rag" aparece 2 vezes em 10 palavras, TF = 0.2
            float termFreq = (float)count / tokens.Count;

            // PASSO B: IDF (Inverse Document Frequency) = mede se a palavra é rara
            // log(total de docs / docs contendo a palavra)
            // Exemplo 1: Palavra "o" aparece em 3 docs (de 3 total)
            //   IDF = log(3/3) = log(1) = 0 (peso ZERO, porque aparece em tudo)
            // Exemplo 2: Palavra "RAG" aparece em 1 doc (de 3 total)
            //   IDF = log(3/1) = log(3) ≈ 1.1 (peso ALTO, porque é rara!)
            float idf = _docFrequency.ContainsKey(token)
                ? (float)Math.Log(_totalDocs / (float)_docFrequency[token])
                : 0f;

            // PASSO C: TF-IDF = multiplicação dos dois
            // Resultado final: peso que a palavra recebe no vetor
            result[token] = termFreq * idf;
        }

        return result;
    }

    // ────────────────────────────────────────────────────────────────────────────
    // Tokenize: Converte texto em lista de palavras (tokens)
    // ────────────────────────────────────────────────────────────────────────────
    // LÓGICA: Remove pontuação e maiúsculas, retorna apenas palavras
    // Exemplo: "Olá, mundo!" → ["olá", "mundo"]
    private static IEnumerable<string> Tokenize(string text)
    {
        // Converte para minúsculas
        var sb = new StringBuilder(text.Length);
        
        // Substitui tudo que não é letra/dígito por espaço
        // Mantém apenas: a-z, A-Z, 0-9
        foreach (var ch in text.ToLowerInvariant())
            sb.Append(char.IsLetterOrDigit(ch) ? ch : ' ');

        // Divide por espaços e remove strings vazias
        return sb.ToString()
            .Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
    }
}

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

class VectorStore(int dim)
{
    // Opções para serialização JSON (formatação legível)
    readonly JsonSerializerOptions _jsonSerializerOptions = new() { WriteIndented = true };
    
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
    
    // ────────────────────────────────────────────────────────────────────────────
    // CAMPOS PRIVADOS
    // ────────────────────────────────────────────────────────────────────────────
    
    // dim: dimensão do vetor (256 números por chunk)
    private readonly int _dim = dim;
    
    // Lista de todos os chunks no banco
    // Cada chunk tem: ID, texto, vetor de 256 floats, e metadados
    private readonly List<Chunk> _chunks = [];
    
    // Calculador TF-IDF (pode ser null, criado sob demanda)
    // Usado para vetorizar textos de forma inteligente
    private TfIdfCalculator? _tfIdf;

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
    // 4. RE-VETORIZA TODOS os chunks (pois o TF-IDF mudou!)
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

        // ETAPA 3: Invalida cache e RE-VETORIZA TODOS
        // Muito importante! O TF-IDF mudou, então precisa recalcular
        _tfIdf = null;
        
        // Reconstrói todos os vetores com novo TF-IDF
        ReVectorizarTodos();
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
    // ReVectorizarTodos: Re-calcula TODOS os vetores (OPÇÃO 1 de TF-IDF)
    // ────────────────────────────────────────────────────────────────────────────
    // QUANDO USAR: Quando novos documentos são adicionados
    // POR QUÊ: O TF-IDF mudou, todos os vetores precisam ser recalculados
    // 
    // LÓGICA:
    // 1. Cria novo TfIdfCalculator baseado em TODOS os chunks atuais
    // 2. Re-vetoriza cada chunk com os novos pesos TF-IDF
    // 3. Substitui os vetores antigos pelos novos
    // 
    // RESULTADO: Todos os chunks sempre com TF-IDF consistente!
    private void ReVectorizarTodos()
    {
        // ETAPA 1: Cria novo calculador TF-IDF com todos os chunks
        // Este calculador conhece a frequência de palavras em TODOS os documentos atuais
        _tfIdf = new TfIdfCalculator(_chunks);

        // ETAPA 2: Re-vetoriza cada chunk
        for (int i = 0; i < _chunks.Count; i++)
        {
            var chunk = _chunks[i];
            
            // Chama Embed() que vai usar o novo _tfIdf
            var newVector = Embed(chunk.Text, _dim);
            
            // Atualiza o chunk com o novo vetor
            // Nota: Records são imutáveis, então criamos um novo
            _chunks[i] = new Chunk(chunk.Id, chunk.Text, newVector, chunk.Metadata);
        }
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
    // Embed: Converte texto em vetor de números (TF-IDF + hashing)
    // ────────────────────────────────────────────────────────────────────────────
    // ENTRADA: Um texto (chunk ou pergunta)
    // SAÍDA: Array de 256 floats (embedding normalizado)
    // 
    // PROCESSO:
    // 1. Calcula TF-IDF de cada palavra
    // 2. Hash cada palavra para um índice (0-255)
    // 3. Soma pesos TF-IDF no array nas posições correspondentes
    // 4. Normaliza (L2 norm) para ter magnitude 1
    private float[] Embed(string text, int dim)
    {
        // ETAPA 1: Inicializa TF-IDF calculator (lazy initialization)
        // Cria apenas uma vez, reusa para todas as vetorizações
        _tfIdf ??= new TfIdfCalculator(_chunks);

        // ETAPA 2: Cria vetor vazio de 256 floats
        var vec = new float[dim];
        
        // ETAPA 3: Calcula TF-IDF de cada palavra do texto
        var tfIdfWeights = _tfIdf.CalculateTfIdf(text);

        // ETAPA 4: Para cada palavra, coloca seu peso TF-IDF no vetor
        foreach (var (token, weight) in tfIdfWeights)
        {
            // Só processa se o peso é relevante (maior que 0)
            if (weight > 0)
            {
                // Transforma palavra em índice (0-255) usando hash
                int idx = StableHashToIndex(token, dim);
                
                // Adiciona peso TF-IDF nesta posição do vetor
                // Nota: múltiplas palavras podem hashear para mesmo índice,
                // então somamos os pesos
                vec[idx] += weight;
            }
        }

        // ETAPA 5: Normalização L2 (deixa vetor com magnitude 1)
        // Isso é importante para que a similaridade do cosseno funcione bem
        float norm = 0f;
        for (int i = 0; i < vec.Length; i++) 
            norm += vec[i] * vec[i];
        norm = (float)Math.Sqrt(norm);

        // Divide cada elemento pela norma
        if (norm > 0f)
            for (int i = 0; i < vec.Length; i++) 
                vec[i] /= norm;

        return vec;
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
