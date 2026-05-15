# ProspectIQ — Gerador de Dados Sintéticos Realistas
**System Design para o Desafio Técnico TSA**

> Documento de design. Implementação fora do escopo deste arquivo (entrega posterior).
> Idioma: pt-BR. Limite: 6 páginas. **Stack: Python (Pydantic + Faker + Instructor + Ollama local). Custo total: $0.**

---

## 1. Visão e princípios de design

O ProspectIQ gera dados de pipeline B2B (companies → contacts → deals → emails → meetings) que sobrevivem a duas validações distintas:

- **Validação estrutural** — FKs, ordem de threads, janelas temporais, distribuições de sentimento por health, latências, no-show rates.
- **Validação qualitativa** — thread memory, tracker richness por indústria, role-aware tone, alinhamento de stage.

Essas duas validações puxam em direções opostas: a primeira pede determinismo e amostragem controlada; a segunda pede texto livre coerente. A decisão de arquitetura central é resolver isso com **dois motores separados** que se comunicam por um único contrato (o `DealContext`):

1. **Skeleton engine** — puramente determinístico. Faker + Pydantic + NumPy. Decide *todas* as variáveis quantitativas e categóricas: IDs, FKs, timestamps, sentiment labels, latências, no-show booleanos, tracker counts, deal value, cycle length, stage path.
2. **Content engine** — produz apenas texto livre. **LLM local via Ollama (Llama 3.1 8B)** condicionado ao skeleton via Instructor + Pydantic. Cache local em disco. Fallback obrigatório para Jinja templates quando Ollama não está disponível.

A regra mental é: *"se algo pode ser amostrado de uma distribuição ou tabela, não chame o LLM"*. Isso significa que ~85% das colunas do output saem com custo zero, e o LLM toca apenas `email.subject`, `email.body`, `meeting.notes`, `company.context_note`, `contact.relationship_note`.

**Por que não SDV/Gretel/MOSTLY AI?** Ferramentas tabulares como CTGAN são feitas para *replicar* distribuições conjuntas de um dataset real. Aqui não existe dataset real do ProspectIQ. E, mesmo se existisse, elas tratam texto como categorical — incompatível com o critério "Contextual richness (+10 emphasis)" do enunciado.

---

## 2. Arquitetura, ferramentas e custo zero

### 2.1 Stack

| Camada | Biblioteca | Por quê |
|---|---|---|
| Schemas e validação atômica | **Pydantic v2** | Type-safe; mesmo modelo serve de contrato para Faker e de `response_model` do LLM |
| Geração estrutural | **Faker** + **NumPy** (truncnorm, beta) | Padrão de mercado; reprodutível com seed |
| LLM structured output | **Instructor** | Suporta nativamente Ollama: `instructor.from_provider("ollama/llama3.1", mode=Mode.JSON)` |
| LLM local | **Ollama** (Llama 3.1 8B, Qwen 2.5 7B, ou Mistral 7B) | Open-source, gratuito, structured output JSON nativo desde 2024 |
| Templates fallback | **Jinja2** | Modo `--no-llm` permite avaliador rodar sem Ollama instalado |
| Validação de DataFrame | **Pandera** | Cross-column rules, integração com Hypothesis |
| Relatório de qualidade | função custom estilo Great Expectations | HTML/JSON com distribuições e amostras anotadas |
| Persistência | **Repository pattern** → Parquet (default), CSV, JSONL, DuckDB | Desacopla geração de I/O |
| Cache LLM | **diskcache** | Chave = `hash(prompt + model + seed)`; re-runs idênticos bit-a-bit |
| CLI | **Typer** | UX limpa, documentação automática |

### 2.2 Estratégia de custo zero

**Restrição operacional:** zero gasto. Solução em três camadas de defesa:

| Camada | Como funciona | Resultado |
|---|---|---|
| **Ollama local** | Llama 3.1 8B rodando no host do avaliador via `ollama pull llama3.1:8b` | Texto de qualidade quase-frontier, sem cloud, $0 |
| **Cache local em disco** | `diskcache` indexada por `hash(prompt + model + seed)`; cache pré-populado pode ir no repo (~10MB) | Re-runs 100% determinísticos e instantâneos |
| **Modo `--no-llm`** | Força Jinja templates | Avaliador roda em <30s sem dependências externas; validação estrutural passa |

Ollama tem [structured outputs JSON nativos desde 2024](https://ollama.com/blog/structured-outputs) e é [integrado nativamente ao Instructor](https://python.useinstructor.com/integrations/ollama/). Llama 3.1 8B roda confortavelmente em laptops com 16GB RAM. Alternativas equivalentes no mesmo Ollama: Qwen 2.5 7B (melhor em PT-BR), Mistral 7B (mais rápido), Phi-3 mini 3.8B (cabe em laptop fraco). A escolha de modelo é flag CLI (`--llm-model`).

### 2.3 Determinismo

LLMs não são determinísticos por padrão, mesmo com `temperature=0`. A solução real é o **cache local indexado por hash do prompt**: na primeira execução o LLM (ou template) produz o texto e ele é persistido; em re-runs com o mesmo `--seed`, o hash bate e o output é idêntico bit-a-bit. O `--seed` controla todo o skeleton (Faker, NumPy, Random); o cache controla o conteúdo. Juntos, garantem reprodutibilidade verdadeira. Um comando `make verify-deterministic` roda o gerador 2× e faz `diff` dos outputs como prova.

---

## 3. Modelo de dados (ERD)

```mermaid
erDiagram
    COMPANIES ||--o{ CONTACTS : "has"
    COMPANIES ||--o{ DEALS : "has"
    CONTACTS ||--o{ DEALS : "primary contact"
    SALES_REPS ||--o{ DEALS : "owns"
    DEALS ||--o{ EMAILS : "contains"
    DEALS ||--o{ MEETINGS : "contains"
    EMAILS ||--o{ EMAILS : "in_reply_to"
    INDUSTRY_PACKS ||--o{ COMPANIES : "configures"
```

**Atributos por entidade** (resumido — `email_id`, `deal_id`, etc. são PKs; campos `*_id` em outras tabelas são FKs):

- **COMPANIES** `{company_id, name, industry, employee_count, growth_stage, hq_region, annual_revenue_usd, context_note}`
- **CONTACTS** `{contact_id, company_id, full_name, title, seniority, email, relationship_note}`
- **SALES_REPS** `{rep_id, full_name, tier, quarter_deals_closed_target}`
- **DEALS** `{deal_id, company_id, primary_contact_id, rep_id, stage, health, value_usd, opened_at, expected_close_at, closed_at, loss_reason}`
- **EMAILS** `{email_id, deal_id, thread_id, direction, sender_id, recipient_ids[], timestamp, subject, body, sequence_index, sentiment, trackers[], reply_latency_hours, in_reply_to_email_id, outcome}`
- **MEETINGS** `{meeting_id, deal_id, title, stage_at_time, scheduled_*, actual_*, attendee_ids[], outcome, notes, sentiment, trackers[], follow_up_action}`

**Chaves críticas**: `email.in_reply_to_email_id` é FK auto-referencial nullable, com invariante `prev.timestamp < this.timestamp` e mesmo `thread_id`; `email.thread_id` é string sintética `{deal_id}-T{n}` permitindo múltiplas threads paralelas (ex.: thread principal + thread com procurement); `email.sequence_index` é inteiro contínuo por thread; `meeting.attendee_ids` contém ≥1 rep_id e ≥1 contact_id.

---

## 4. Business logic

### 4.1 Deal value e stage timing

```
amount = base_acv[industry][growth_stage] * (employee_count ^ 0.6) * stage_multiplier * jitter(0.85, 1.15)
```

O expoente sublinear (0.6) reflete que ACV cresce com tamanho da empresa, mas não linearmente — empresas grandes negociam desconto por volume. Stage timing por truncated-normal, calibrado com [Optifai 2025 (N=687 companies)](https://optif.ai/learn/questions/sales-cycle-length-benchmark/) e [Digital Bloom Pipeline Performance 2025](https://thedigitalbloom.com/learn/pipeline-performance-benchmarks-2025/):

| Segmento | ACV típico | Cycle P50 | Range usado no gerador |
|---|---|---|---|
| SaaS Startup | <$15K | 30–45d | TruncNorm(μ=35, σ=10, [14, 60]) |
| SaaS Enterprise | >$100K | 80–120d | TruncNorm(μ=80, σ=20, [45, 120]) |
| Healthcare Enterprise | >$100K | 100–150d | TruncNorm(μ=100, σ=25, [60, 180]) |
| FinServ Enterprise | >$100K | 90–130d | TruncNorm(μ=90, σ=22, [60, 150]) |
| Manufacturing Ent. | >$100K | 95–160d | TruncNorm(μ=95, σ=25, [60, 180]) |

Enunciado limita 30–90d; valores acima são re-amostrados via rejection sampling.

### 4.2 Health → response patterns

Health é a **variável que ancora múltiplas distribuições simultaneamente** — sentiment mix, reply latency, no-show rate:

| Health | % Positive | % Neutral | % Negative | Mediana latency (h) | No-show |
|---|---|---|---|---|---|
| Positive | 60% (55–70) | 30% (25–35) | 7% (≤10) | 24 | 5% |
| Neutral | 32% (25–40) | 42% (35–50) | 20% (15–25) | 60 | 12% |
| Negative | 15% (≤20) | 38% (30–45) | 45% (35–55) | 144 | 25% |

**Detalhe crítico**: amostragem independente (`np.random.choice` com pesos) em deals com poucos emails (3–5) estoura os limites por ruído amostral. O gerador usa **sampling estratificado por deal**: `round(N * target_pct)` emails de cada label, ordem embaralhada. Cada deal individualmente respeita a distribuição.

Win rate por health: Positive 0.70, Neutral 0.35, Negative 0.10. Distribuição de health (~30/40/30) produz win rate global ~26%, dentro do [benchmark mediano B2B SaaS de 21%](https://thedigitalbloom.com/learn/pipeline-performance-benchmarks-2025/).

### 4.3 Cadência, meetings e qualification framework

Cadência direto do enunciado, corroborada por [Salesloft (200M interactions, 16 toques médios)](https://salesloft.com/resources/blog/best-practices-benchmarks-sales-cadences/) e [Outreach 2025 (replies em ≤7 toques)](https://www.outreach.io/resources/blog/sales-2025-data-analysis). Meetings: Discovery → Demo → Tech Deep Dive → Proposal Review → Final Decision, espaçamento 5–10 dias (uniforme). Outcomes ajustados por health. Qualification framework por consenso de mercado ([Salesforce](https://www.salesforce.com/blog/sales/bant-vs-meddic/), [MEDDICC](https://meddicc.com/resources/meddicc-versus-other-qualification-frameworks-like-bant)): BANT early-funnel → MEDDIC late-funnel.

---

## 5. Consistência e sequence diagram

### 5.1 Sequence diagram da generation flow

```mermaid
sequenceDiagram
    autonumber
    participant U as CLI (--seed 42)
    participant S as Skeleton Engine
    participant C as Content Engine
    participant V as Validation
    participant R as Repository

    U->>S: load IndustryPack(s) + RNG(seed)
    S->>S: sample companies, contacts, reps
    S->>S: build deal timeline (cycle, stage path, health, $)
    S->>S: plan email slots (sentiment, latency, trackers)
    S->>S: plan meeting slots (titles, dates, attendees)
    S-->>U: DealContext (JSON skeleton)

    loop For each entity needing free text
        U->>C: render prompt(slot, thread_state)
        alt cache hit (hash match)
            C-->>U: cached text (deterministic)
        else cache miss + Ollama available
            C->>C: Ollama local (Llama 3.1 8B, temp=0)
            C->>C: validate via Pydantic, retry x2
            C-->>U: text + write cache
        else no LLM available
            C->>C: render Jinja template (fallback)
            C-->>U: templated text
        end
        U->>U: update thread running_summary
    end

    U->>V: full DataFrames
    V->>V: Pydantic atomic + Pandera FK/cross-col
    V->>V: distribution gates + tracker coverage
    V-->>U: quality_report.html

    U->>R: persist outputs (parquet/csv/json/duckdb)
    R-->>U: file paths
```

> O `.docx` companheiro contém o mesmo diagrama renderizado como PNG em estilo UML clássico (lifelines, activation bars, fragmentos `loop` e `alt` com tab labels).

### 5.2 Thread memory e prevenção de contradições

Três técnicas evitam "LLM amnesia": (a) **running summary** atualizado a cada email, mantendo contexto compacto; (b) **fixed cast principle** — o LLM recebe a lista de contatos válidos e é proibido de inventar personagens; (c) **stage-aware reasoning** — prompt diz explicitamente "este email está no stage X, anterior no Y". Guardrails adicionais: timestamps em business hours 9h–18h no fuso da `hq_region`; `opened_at` distribuído nos últimos 12 meses; trackers limitados a 0–2 por email, integrados naturalmente, não como checklist.

### 5.3 Validação em três camadas

1. **Pydantic** (atomic, na geração) — types, enums, regex (email, ISO8601).
2. **Pandera** (DataFrame inteiro) — cross-column: `email.timestamp ∈ deal window`, `in_reply_to.timestamp < this.timestamp`, `sequence_index` contínuo, `meeting.scheduled_start ≤ closed_at`.
3. **Property-based tests** (Hypothesis) — invariantes: latência inbound = `timestamp − prev_timestamp`; todo `Closed-Won` tem `closed_at`.

---

## 6. Escalabilidade — Industry Packs

Adicionar uma indústria = **criar um arquivo YAML**. Cada pack define cycle distributions, ACV ranges, role pools, trackers (≥5 distintos por canal, conforme enunciado), email topics por stage, loss reasons. Os 4 packs do MVP cobrem trackers industry-specific calcados no padrão [Gong Smart Trackers](https://www.gong.io/blog/introducing-generation-3-conversation-understanding): HIPAA/Epic/EHR (Healthcare), SOC2/SSO/API limits (SaaS), PCI-DSS/KYC/AML (FinServ), ERP/MES/OEE (Manufacturing).

```yaml
# industry_packs/healthcare.yaml
deal_cycle_days:
  enterprise: {mu: 100, sigma: 25, low: 60, high: 180}
acv_usd:
  enterprise: {min: 100000, max: 2000000}
role_pools:
  buyer_personas: [CMIO, CMO, VP Clinical Operations]
  technical:      [EHR Admin, HL7 Integration Lead, Privacy Officer]
trackers:
  compliance: [HIPAA, PHI, BAA, HITRUST]
  technical:  [Epic, Cerner, HL7, FHIR, EMR integration]
loss_reasons: [compliance risk, IT roadmap conflict, Epic-native solution chosen]
```

Padrões aplicados: **Strategy** (cada pack é uma estratégia), **Factory** (`DealFactory` consome pack e produz `Deal`), **Builder** (`EmailThreadBuilder` mantém estado crescente), **Repository** (troca de sink sem mexer em geração). Quando uma indústria precisa de lógica nova (ex.: Education com fiscal-year cycles), basta subclassar `IndustryPack` — *dados em YAML, comportamento polimórfico via classe quando necessário*. Evita `if industry == "X"` no código.

---

## 7. Métricas, CLI e riscos

### 7.1 Quality report (auto-gerado)

| Métrica | Como é calculada | Aceite |
|---|---|---|
| Schema compliance | % records que passam Pydantic sem retry | ≥99% |
| FK resolution | Pandera `relationships` check | 100% |
| Thread continuity | `in_reply_to.timestamp < this` em toda thread | 100% |
| Sentiment % por health | vs targets §4.2 com folga do enunciado | dentro do range |
| Wasserstein distance | `cycle_days` gerado vs target paramétrico | <0.15 (normalizado) |
| Tracker coverage | ≥5 distintos em emails E meetings por indústria | conforme enunciado |
| Context carryover | regex de 50 emails late-stage ("as discussed", etc.) | ≥40% contém referência |
| Discriminator AUC (opcional) | logístico em 30 gerados vs 30 escritos à mão | ~0.5 (indistinguível) |

TSTR (Train-Synthetic-Test-Real) não se aplica (sem dataset real público). Substituído pelas métricas acima.

### 7.2 CLI

```bash
python -m prospectiq.generate --seed 42                # default (Ollama se disponível)
python -m prospectiq.generate --seed 42 --no-llm       # apenas Jinja, sem Ollama
python -m prospectiq.generate --seed 42 --companies 15 \
                              --industries saas,healthcare,finserv
python -m prospectiq.generate --seed 42 --llm-model qwen2.5:7b  # trocar modelo
make verify-deterministic                              # roda 2× e diffa para provar reprodutibilidade
```

### 7.3 Riscos sinalizados

- **Ollama não instalado no avaliador** — mitigado por `--no-llm` + cache pré-populado no repo.
- **Sentiment ranges estourados em deals curtos** — sampling estratificado por deal.
- **Trackers virando keyword stuffing** — prompt limita 0–2 por email; integração natural.
- **Roles alucinados pelo LLM** — cast travado no skeleton; LLM não inventa personagens.
- **Demo data não-temporal** — `opened_at` distribuído nos últimos 12 meses.

---

## Referências

**Benchmarks**: Salesloft 200M interactions (https://salesloft.com/resources/blog/research-200-million-sales-interactions-cracks-code-cadences/); Outreach 2025 Data Report (https://www.outreach.io/resources/blog/sales-2025-data-analysis); Optifai Sales Cycle N=687 (https://optif.ai/learn/questions/sales-cycle-length-benchmark/); Digital Bloom Pipeline Benchmarks 2025 (https://thedigitalbloom.com/learn/pipeline-performance-benchmarks-2025/).

**Conversation intelligence**: Gong Gen3 Smart Trackers (https://www.gong.io/blog/introducing-generation-3-conversation-understanding); Fireflies meeting templates (https://fireflies.ai/blog/how-to-take-meeting-notes/).

**Qualification frameworks**: Salesforce BANT vs MEDDIC (https://www.salesforce.com/blog/sales/bant-vs-meddic/); MEDDICC framework comparison (https://meddicc.com/resources/meddicc-versus-other-qualification-frameworks-like-bant).

**Stack técnico (todas as ferramentas gratuitas / open-source)**: Ollama structured outputs (https://ollama.com/blog/structured-outputs); Instructor + Ollama integration (https://python.useinstructor.com/integrations/ollama/); Pandera (https://pythondatabench.com/article/data-validation-python-pandera-practical-guide); SDV (https://docs.sdv.dev/sdv) — referência para a decisão de NÃO usar; arXiv 2506.17847, SDV vs Synthcity benchmark (https://arxiv.org/html/2506.17847v1).
