# Estimativa do fator Q e da refletividade com rede neural híbrida e lei de atenuação aprendida

**Projeto final — PPGEEC2327: Tópicos Especiais em Processamento Inteligente da Informação (UFRN)**
**Aluno:** Leandro Farias · **Professor:** Tiago Barros

[![Abrir 01 no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leandrofarias13/PPGEEC2327_FinalProject/blob/main/01_gen_data.ipynb) `01_gen_data.ipynb` · [![Abrir 02 no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leandrofarias13/PPGEEC2327_FinalProject/blob/main/02_Q_r_estimation.ipynb) `02_Q_r_estimation.ipynb`

## Resumo

O projeto reproduz a rede neural híbrida semissupervisionada (HDNN) de Liu et al. (2026), que estima o fator de qualidade Q e a refletividade r de uma seção sísmica a partir de poucos poços rotulados e da reconstrução física do dado em todos os traços. A física usada no treino é um modelo convolucional não estacionário com a lei de atenuação de Kolsky–Futterman (KF), que supõe Q constante na frequência.

A contribuição deste trabalho é trocar essa lei fixa por uma **lei de atenuação aprendida nos poços**, onde Q e r são conhecidos. Os testes usam o modelo Marmousi II com dois dados sintéticos de mesmo Q e mesma refletividade: um gerado com a lei KF e outro com um sólido linear padrão (SLS, Zener) com relaxação em 10 Hz.

**Resultado principal.** Quando a lei do dado não é a KF, a HDNN padrão dobra o erro de Q, e a refletividade estimada ganha oscilações (o PCC de r cai de 0,86 para 0,62). Com a lei aprendida em só dois poços, o erro de Q volta ao nível do caso ideal e a refletividade melhora (PCC de r de 0,92). No dado KF, a lei aprendida não muda o resultado.

## Sumário

1. [Motivação](#motivação)
2. [Método](#método)
3. [Dados](#dados)
4. [Experimentos e resultados](#experimentos-e-resultados)
5. [Conclusões e limitações](#conclusões-e-limitações)
6. [Conteúdo do repositório](#conteúdo-do-repositório)
7. [Como executar](#como-executar)
8. [Referências](#referências)

## Motivação

Ao se propagar, a onda sísmica perde energia de forma seletiva: as altas frequências são mais atenuadas, e a wavelet fica mais larga e com a fase alterada com a profundidade. O fator de qualidade **Q** mede essa perda (quanto menor Q, maior a atenuação). Estimar Q é útil por dois motivos: Q é um indicador de litologia e de fluidos (gás, por exemplo, reduz Q), e conhecer Q permite compensar a atenuação e recuperar a **refletividade r**, que é o que a interpretação procura.

A HDNN de Liu et al. (2026) estima Q e r juntos, traço a traço, combinando duas fontes de informação: os **poços**, onde Q e r são conhecidos (rótulos), e o **modelo físico**, que obriga Q e r estimados a reproduzirem o dado observado em todos os traços. O modelo físico depende de uma lei de atenuação, e a HDNN usa a de Kolsky–Futterman. Se o meio atenua de outro jeito, o operador fica errado, e a rede compensa esse erro distorcendo Q e r. Este trabalho mede esse efeito e propõe aprender a lei a partir dos próprios poços.

## Método

### Modelo direto com atenuação

O traço sísmico é descrito pelo modelo convolucional não estacionário de Margrave, escrito em função de $q = 1/Q$. Cada amostra $k$ (tempo duplo $t_k$, refletividade $r_k$) contribui com a wavelet $W$ já modificada pelo caminho acima dela:

```math
s(t) = \mathcal F^{-1}\Big[W(\omega)\sum_k r_k\,e^{F(\omega)\,T_k}\,e^{-i\omega t_k}\Big],\qquad T_k = \Delta t\sum_{j \lt k} q_j .
```

Toda a lei de atenuação está na função $F(\omega)$: a parte real dá a perda de amplitude, e a imaginária, a dispersão (a velocidade de fase varia com a frequência). Para o KF,

```math
F_{KF}(\omega) = -\frac{\omega}{2} + i\,\frac{\omega}{\pi}\ln\frac{\omega}{\omega_{ref}} .
```

### Duas leis de atenuação: KF e SLS

- **Kolsky–Futterman (KF):** Q constante com a frequência. É a lei do operador da HDNN padrão.
- **SLS (Zener) com relaxação em 10 Hz:** um mecanismo de relaxação, com Q que varia com a frequência, $Q(f) = Q_{min}\,(1 + x^2)/(2x)$, com $x = f/f_{relax}$. Com $f_{relax}$ = 10 Hz, o pico de atenuação fica abaixo da banda do sinal, e na banda Q cresce quase proporcionalmente à frequência.

O SLS é ancorado em 30 Hz: nessa frequência ele tem exatamente a atenuação e a velocidade de fase do KF com o mesmo Q. Assim, o rótulo (Q em 30 Hz) é o mesmo nos dois dados, e a diferença entre eles vem só do comportamento da lei nas outras frequências.

![Leis SLS e KF](figuras/figs_01/02_leis.png)
*(a) Atenuação de cada lei relativa ao rótulo, $Q_{eq}(f)/Q$, com o espectro da wavelet em cinza; (b) velocidade de fase; (c, d) uma reflexão após 2 s de propagação, no tempo e em frequência. Com o SLS, a wavelet chega com muito mais alta frequência do que com o KF.*

### A HDNN e a perda semissupervisionada

A rede (312 mil parâmetros) recebe um traço e devolve, amostra a amostra, $\hat q$ e $\hat r$:

- **MFEM** (extração de características em várias escalas): três ramos convolucionais (núcleos 1, 3 e 5), convolução de integração e blocos convolucionais dilatados com atenção de canal (ECA);
- **TFEM** (características temporais): codificação posicional, Transformer (3 camadas, 4 cabeças) e GRU bidirecional;
- **saídas:** as características das duas partes são concatenadas e passam por uma GRU e duas camadas lineares, com $\hat q = q_{max}\,\mathrm{sigmoid}(z_q)$ e $\hat r = r_{esc}\,z_r$.

A perda combina os rótulos dos poços e a reconstrução física do dado:

```math
\mathcal L = \lambda\Big[\lambda_Q\lVert\hat q - q\rVert^2 + \lambda_r\lVert\hat r - r\rVert^2 + \alpha_1\lVert\mathrm{SoftShrink}(\hat r)\rVert_1 + \alpha_2\lVert\hat r\rVert_1\Big] + \beta\,\big\lVert\mathcal F(\hat q, \hat r) - d\big\rVert^2 .
```

Os termos entre colchetes (rótulos e esparsidade de r) usam só os poços. A **reconstrução** $\mathcal F(\hat q, \hat r)$, que é o modelo direto acima, usa os poços e os traços sem rótulo. A lei de atenuação dentro de $\mathcal F$ é a única diferença entre os experimentos.

### Proposta: lei de atenuação aprendida nos poços

A lei é representada por uma soma de $L$ mecanismos de relaxação (sólido linear padrão generalizado), com frequências log-espaçadas entre 3 e 150 Hz:

```math
F_\theta(\omega) = \sum_{l=1}^{L} w_l\,\frac{-i\omega\,\omega_l}{\omega_l + i\omega} - i\omega c .
```

Os pesos são restritos a $\mathrm{Re}\,F(\omega_m) = -\omega_m/2$ em 30 Hz, para que o Q do operador continue sendo o Q em 30 Hz (o rótulo). Nos poços, Q e r são conhecidos, e só os parâmetros $\theta$ da lei são desconhecidos. Eles minimizam o desajuste entre os traços modelados e os observados nos dois poços,

```math
J(\theta) = \tfrac12\sum_{i\,\in\,\text{poços}}\Big\lVert\frac{s_i(\theta) - d_i}{s}\Big\rVert^2 ,
```

pelo método de Levenberg–Marquardt, com jacobiano analítico. O número de mecanismos $L$ é o primeiro a partir do qual aumentar $L$ reduz o desajuste em menos de 5%. A lei aprendida substitui o KF no operador da HDNN; a rede, a perda e o treino continuam os mesmos.

![Lei aprendida nos poços](figuras/figs_02/01_lei_aprendida.png)
*(a) Desajuste nos poços em função do número de mecanismos (estrela: L escolhido, 20 no dado KF e 10 no dado SLS); (b) atenuação de cada lei relativa ao rótulo: a lei aprendida no dado KF fica sobre o KF, e a aprendida no dado SLS se afasta dele; (c) num poço do dado SLS, o traço modelado com Q e r verdadeiros erra 64% com o operador KF e 0,03% com a lei aprendida.*

## Dados

### Modelo Marmousi II

Os dados são sintéticos, gerados a partir do modelo elástico Marmousi II (Martin, Wiley e Marfurt, 2006):

- 1300 traços (uma coluna do modelo a cada 5, ou 6,25 m entre traços, com x de 0 a 8,1 km), convertidos de profundidade para tempo duplo e cortados entre 0,55 e 2,70 s (1075 amostras, amostragem de 2 ms);
- **Q = 50·Vp^0,5** nos sedimentos (Vp em km/s; Q entre 51 e 106) e Q = 10⁴ na água;
- refletividade calculada pela impedância (Vp × densidade);
- wavelet Ricker de 30 Hz.

![Modelo Marmousi II em tempo](figuras/figs_01/01_modelo.png)
*Vp, Q (rótulo, em 30 Hz) e refletividade do Marmousi II em tempo duplo.*

### Poços

Dois traços fazem o papel de poços, com Q e r conhecidos: os traços 455 e 975 (x = 2,8 e 6,1 km). Os outros 1298 traços só têm o sismograma, e é neles que as estimativas são avaliadas.

![Q e refletividade com a posição dos poços](figuras/figs_01/01b_modelo_e_pocos.png)

### Dois dados com leis de atenuação diferentes

Com o mesmo modelo, os mesmos rótulos e o mesmo operador convolucional, foram gerados dois dados: um com a lei KF e outro com a lei SLS de 10 Hz. A diferença entre eles cresce com o tempo, porque a atenuação se acumula ao longo do caminho.

![Dados SLS e KF](figuras/figs_01/03_secoes.png)
*Dado SLS, dado KF e a diferença entre eles (escala × 5).*

![Erro de modelo e espectro](figuras/figs_01/04_erro_e_espectro.png)
*Esquerda: diferença relativa (NRMS) entre os dois dados por janela de 300 ms. É o tamanho do erro de modelo que um operador KF encontra no dado SLS, e chega a 50% no fundo da seção. Direita: espectro médio na janela de 2,2–2,6 s; o dado SLS preserva muito mais as altas frequências.*

## Experimentos e resultados

São quatro experimentos, com a mesma rede, perda, hiperparâmetros, semente e poços; só mudam o dado e a lei do operador:

| # | Operador da HDNN | Dado | O que mostra |
|---|---|---|---|
| 1 | KF | KF | operador correto: referência (reprodução do artigo) |
| 2 | KF | SLS | o efeito do erro de lei na HDNN padrão |
| 3 | lei aprendida | KF | a lei aprendida não atrapalha quando o KF já é o correto |
| 4 | lei aprendida | SLS | o ganho da proposta |

Cada treino tem 300 épocas, com os dois poços e 32 traços sem rótulo por passo (Adam, taxa de aprendizado com decaimento por cosseno). Fica a época com a menor reconstrução na seção inteira, critério que não usa rótulos. As métricas são calculadas nos 1298 traços sem rótulo, abaixo do fundo do mar.

| # | Operador da HDNN | Dado | RMSE de Q | PCC de Q | RMSE de r | PCC de r |
|---|---|---|---|---|---|---|
| 1 | KF | KF | 2,65 | 0,962 | 0,0099 | 0,860 |
| 2 | KF | SLS | 5,64 | 0,891 | 0,0174 | 0,623 |
| 3 | lei aprendida | KF | 2,64 | 0,962 | 0,0105 | 0,843 |
| 4 | lei aprendida | SLS | 2,81 | 0,959 | 0,0075 | 0,924 |

Para referência, o artigo relata RMSE de Q de 1,75 e PCC de 0,99, e RMSE de r de 0,0030 e PCC de 0,91. A configuração deste trabalho (recorte do modelo, relação entre Q e Vp, apenas dois poços) não é a mesma, então a comparação é só de ordem de grandeza.

![Métricas dos quatro experimentos](figuras/figs_02/02_metricas.png)
*RMSE e PCC de Q e de r nos traços sem rótulo. Azul: HDNN com operador KF; vermelho: HDNN com lei aprendida.*

### Fator Q

![Q estimado nos quatro experimentos](figuras/figs_02/03_secoes_Q.png)
*Q verdadeiro e estimado (linhas tracejadas: poços). Em cima, dado KF; embaixo, dado SLS.*

![Erro relativo de Q](figuras/figs_02/04_erro_Q.png)
*Erro relativo de Q em cada experimento e sua mediana ao longo do tempo. Com o operador KF no dado SLS, Q fica superestimado em cerca de 20% no meio da seção; com a lei aprendida, o erro volta ao nível do dado KF.*

![Perfis de Q em traços sem rótulo](figuras/figs_02/06_perfis_Q.png)
*Perfis de Q em três traços sem rótulo, longe dos poços.*

### Refletividade

![Refletividade estimada nos quatro experimentos](figuras/figs_02/05_secoes_r.png)
*Refletividade verdadeira e estimada. Com o operador KF no dado SLS, a refletividade ganha oscilações fortes em profundidade; com a lei aprendida, ela volta a acompanhar a verdadeira.*

### Leitura dos resultados

- **Experimento 1:** a reprodução do artigo funciona com só dois poços.
- **Experimento 2:** o SLS atenua menos as altas frequências, e o operador KF só consegue explicar isso com um Q maior. O erro de Q dobra, e a refletividade absorve o resto do erro de modelo na forma de oscilações.
- **Experimentos 3 e 4:** a lei aprendida (10 mecanismos no dado SLS) corrige o erro de modelo no dado SLS e dá o mesmo resultado do KF no dado KF. No dado SLS, a refletividade fica até melhor que a do experimento 1.

O desajuste da reconstrução e as curvas de treino estão em [`figuras/figs_02/07_reconstrucao_e_treino.png`](figuras/figs_02/07_reconstrucao_e_treino.png).

## Conclusões e limitações

**Conclusões.**
- Com 2 poços, a HDNN reproduz o artigo no dado KF.
- Com a lei de atenuação errada no operador, o erro de Q dobra e r oscila.
- A lei aprendida nos poços corrige o dado SLS sem piorar o dado KF.

**Limitações.**
- Dado sintético, sem ruído e gerado pelo mesmo modelo convolucional do operador.
- Wavelet conhecida; Q atrelado a Vp.
- Uma só lei para a seção, aprendida em 2 poços; o critério de escolha de L é heurístico.
- Um treino por caso (uma semente), sem medida de variabilidade.

**Próximos passos.** Incluir ruído e estimar a wavelet; usar Q independente de Vp e leis que variam na seção; testar com dados modelados por equação de onda e com dado real; variar o número de poços e as sementes; aprender a lei junto com a rede, no mesmo treino.

## Conteúdo do repositório

```
PPGEEC2327_FinalProject/
├── README.md                  este arquivo
├── LICENSE                    licença MIT
├── apresentacao.pptx          apresentação do projeto
├── 01_gen_data.ipynb          geração dos dados sintéticos (KF e SLS)
├── 02_Q_r_estimation.ipynb    HDNN com operador KF × HDNN com lei aprendida, nos dois dados
├── data/
│   ├── MODEL_*_1.25m.bin      Marmousi II original, Vp e densidade (fora do Git; baixados pelo notebook 01)
│   ├── marmousi2_modelo.npz   modelo e rótulos: Q (em 30 Hz), refletividade, Vp, densidade, eixos
│   ├── marmousi2_kf.npz       dado atenuado com a lei KF
│   ├── marmousi2_sls10.npz    dado atenuado com a lei SLS de 10 Hz
│   └── hdnn/
│       ├── leis_aprendidas.npz        leis aprendidas nos poços
│       └── pred_<op>_dado_<dado>.npz  Q, r e reconstrução previstos em cada experimento
├── models/
│   └── hdnn_<op>_dado_<dado>.pt       redes treinadas dos 4 experimentos
└── figuras/
    ├── figs_01/               figuras do notebook 01
    └── figs_02/               figuras do notebook 02
```

Nos nomes, `<op>` é o operador da HDNN (`kf` ou `lei`, de lei aprendida) e `<dado>` é o dado de entrada (`kf` ou `sls`).

Os dois binários do Marmousi II têm 152 MB cada e passam do limite de 100 MB do GitHub, por isso não estão no repositório. Eles ficam na [pasta do projeto no Google Drive](https://drive.google.com/drive/folders/12ektRJ8nxJtOFRKk0eEBF4ZjqZ8PKdCU?usp=sharing), que também tem uma cópia de todo o resto, e o notebook 01 os baixa para `data/` quando não os encontra.

## Como executar

Os notebooks estão salvos com todas as saídas, então os resultados podem ser lidos sem executar nada.

**Ambiente.** Python 3.10 ou mais recente, com NumPy, Matplotlib, PyTorch e Jupyter.

Nenhum caminho precisa ser ajustado: cada notebook usa a própria pasta como pasta do projeto.

- **No computador (Jupyter ou VS Code):** clone o repositório (`git clone https://github.com/leandrofarias13/PPGEEC2327_FinalProject.git`) e abra os notebooks na pasta clonada.
- **No Google Colab, pelo GitHub:** use os botões *Open in Colab* no topo. Se o Colab pedir acesso ao Google Drive, você pode recusar: sem a pasta no Drive, a primeira célula de código clona o repositório em `/content`. Nesse caso, os arquivos gerados ficam só na sessão do Colab.
- **No Google Colab, pelo Google Drive:** copie a [pasta do projeto](https://drive.google.com/drive/folders/12ektRJ8nxJtOFRKk0eEBF4ZjqZ8PKdCU?usp=sharing) para o seu Drive e abra os notebooks por lá. A primeira célula monta o Drive (é preciso autorizar) e localiza a pasta procurando o próprio notebook.

**Ordem.**

1. `01_gen_data.ipynb` (opcional, CPU, alguns minutos). Lê os binários originais do Marmousi II em `data/` (baixados do Google Drive do projeto se faltarem, ~300 MB; a fonte original é a página [AGL Elastic Marmousi](https://wiki.seg.org/wiki/AGL_Elastic_Marmousi) do SEG Wiki) e gera os três arquivos `.npz` de `data/`, que já estão incluídos.
2. `02_Q_r_estimation.ipynb`. Como as redes treinadas (`models/`) e as previsões (`data/hdnn/`) estão incluídas, o notebook pula o treino e roda em poucos minutos, inclusive sem GPU. Para treinar do zero, apague os arquivos `models/*.pt` e `data/hdnn/pred_*.npz`: cada um dos 4 treinos leva cerca de 20 min numa GPU L4. As leis aprendidas (`data/hdnn/leis_aprendidas.npz`) também são lidas do disco quando existem; apague o arquivo para refazê-las (poucos segundos em CPU).

## Referências

- Liu et al. (2026). Q-factor and reflectivity estimation using semi-supervised hybrid deep neural networks. *Journal of Geophysics and Engineering*, 23(4), 1400–1415. https://doi.org/10.1093/jge/gxag049
- Martin, G. S., Wiley, R. e Marfurt, K. J. (2006). Marmousi2: An elastic upgrade for Marmousi. *The Leading Edge*, 25(2), 156–166.

## Licença

Código sob a licença MIT (ver `LICENSE`). O modelo Marmousi II é de Martin, Wiley e Marfurt (2006), distribuído pelo SEG Wiki.
