import re
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px


# -----------------------------
# Helpers
# -----------------------------
def _norm_text(x) -> str:
    if pd.isna(x):
        return ""
    return re.sub(r"\s+", " ", str(x)).strip().upper()


def normalize_cliente(x) -> str:
    """Normaliza códigos de cliente vindos do Excel (evita 2061290.0 etc.)."""
    if pd.isna(x):
        return ""
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        if np.isfinite(x) and abs(x - int(x)) < 1e-9:
            return str(int(x))
    s = str(x).strip()
    if re.fullmatch(r"\d+\.0", s):
        s = s[:-2]
    return s


def parse_money(series: pd.Series) -> pd.Series:
    """Converte valores monetários que podem vir como número ou texto (R$, milhar, vírgula)."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").fillna(0.0)

    s = series.astype(str)
    s = (
        s.str.replace("R$", "", regex=False)
         .str.replace("\u00a0", "", regex=False)
         .str.replace(" ", "", regex=False)
    )
    # Formato pt-BR: 1.234,56 -> 1234.56
    s = s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce").fillna(0.0)


def parse_client_input(text: str) -> list[str]:
    if not text or not text.strip():
        return []
    parts = re.split(r"[,\n;\t ]+", text.strip())
    parts = [p.strip() for p in parts if p.strip()]
    norm = []
    for p in parts:
        if re.fullmatch(r"\d+\.0", p):
            p = p[:-2]
        norm.append(p)
    return sorted(set(norm))


def pick_column(df: pd.DataFrame, options: list[str]) -> str | None:
    cols = list(df.columns)
    for o in options:
        if o in cols:
            return o
    return None


@st.cache_data(show_spinner=False)
def load_excel(uploaded_file, sheet_name=0) -> pd.DataFrame:
    """
    sheet_name:
      - 0 (default): primeira aba
      - str: nome da aba
      - None: lê todas as abas e usa a primeira por padrão (robusto)
    """
    df = pd.read_excel(uploaded_file, sheet_name=sheet_name)

    # Se vier dict (múltiplas abas), pega a primeira aba
    if isinstance(df, dict):
        first_sheet = list(df.keys())[0]
        df = df[first_sheet]

    df.columns = [str(c).strip() for c in df.columns]
    return df


def build_official(df: pd.DataFrame) -> pd.DataFrame:
    col_cliente = pick_column(df, ["Cliente"])
    col_receita = pick_column(df, ["Comissão XP", "Comissao XP"])
    col_linha = pick_column(df, ["Linha Receita", "Linha de Receita", "Linha Receita "])
    col_nome_ai = pick_column(df, ["Nome AI", "Nome A.I.", "Assessor"])
    col_classe = pick_column(df, ["Produto/Categoria XP", "Produto /Categoria XP", "Produto/Categoria"])
    col_nivel1 = pick_column(df, ["Nível 1", "Nivel 1", "Nível1", "Nivel1"])

    missing = [k for k, v in {
        "Cliente": col_cliente,
        "Comissão XP": col_receita,
        "Linha Receita": col_linha,
        "Nome AI": col_nome_ai,
        "Produto/Categoria XP": col_classe,
        "Nível 1": col_nivel1,
    }.items() if v is None]

    if missing:
        raise ValueError(
            f"Arquivo OFICIAL: colunas não encontradas: {missing}.\n"
            f"Colunas disponíveis: {list(df.columns)}"
        )

    out = pd.DataFrame({
        "Fonte": "Oficial",
        "Cliente": df[col_cliente].map(normalize_cliente),
        "Receita": parse_money(df[col_receita]),
        "Linha Receita": df[col_linha].astype(str),
        "Nome AI": df[col_nome_ai].astype(str),
        "Classe": df[col_classe].astype(str),        # Produto/Categoria XP
        "Nivel1_original": df[col_nivel1].astype(str),
    })

    mask_fee = out["Classe"].map(_norm_text).eq("FEE FIXO")
    out["Nível 1"] = np.where(mask_fee, out["Classe"], out["Nivel1_original"])
    out = out.drop(columns=["Nivel1_original"])

    out = out[out["Cliente"].astype(str).str.len() > 0]  # remove vazios
    return out


def build_acompanhamento(df: pd.DataFrame) -> pd.DataFrame:
    col_cliente = pick_column(df, ["Cliente"])
    col_receita = pick_column(df, ["Receita Bruta", "Receita"])
    col_classe = pick_column(df, ["Classe do Ativo", "Classe Ativo", "Classe"])
    col_nivel1 = pick_column(df, ["Nível 1", "Nivel 1", "Nível1", "Nivel1"])
    col_nome_ai = pick_column(df, ["Nome AI", "Nome A.I.", "Assessor"])

    missing = [k for k, v in {
        "Cliente": col_cliente,
        "Receita Bruta": col_receita,
        "Classe do Ativo": col_classe,
        "Nível 1": col_nivel1,
        "Nome AI": col_nome_ai,
    }.items() if v is None]

    if missing:
        raise ValueError(
            f"Arquivo ACOMPANHAMENTO: colunas não encontradas: {missing}.\n"
            f"Colunas disponíveis: {list(df.columns)}"
        )

    out = pd.DataFrame({
        "Fonte": "Acompanhamento",
        "Cliente": df[col_cliente].map(normalize_cliente),
        "Receita": parse_money(df[col_receita]),
        "Linha Receita": "",  # não existe no acompanhamento (mantemos para padronizar)
        "Nome AI": df[col_nome_ai].astype(str),
        "Classe": df[col_classe].astype(str),        # Classe do Ativo
        "Nivel1_original": df[col_nivel1].astype(str),
    })

    mask_fee = out["Classe"].map(_norm_text).eq("FEE FIXO")
    out["Nível 1"] = np.where(mask_fee, out["Classe"], out["Nivel1_original"])
    out = out.drop(columns=["Nivel1_original"])

    out = out[out["Cliente"].astype(str).str.len() > 0]
    return out


def empty_base_df(fonte: str) -> pd.DataFrame:
    """Cria DF vazio com o schema padrão, para permitir rodar com 1 arquivo só."""
    return pd.DataFrame({
        "Fonte": pd.Series(dtype="object"),
        "Cliente": pd.Series(dtype="object"),
        "Receita": pd.Series(dtype="float64"),
        "Linha Receita": pd.Series(dtype="object"),
        "Nome AI": pd.Series(dtype="object"),
        "Classe": pd.Series(dtype="object"),
        "Nível 1": pd.Series(dtype="object"),
    }).assign(Fonte=fonte).iloc[0:0]


def brl(x: float) -> str:
    try:
        return f"R$ {x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    except Exception:
        return str(x)


def to_excel_bytes(df: pd.DataFrame, sheet_name="Dados") -> bytes:
    buff = BytesIO()
    with pd.ExcelWriter(buff, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)
    return buff.getvalue()


def apply_common_filters(df: pd.DataFrame, sel_ai, sel_classes, sel_n1, sel_linhas=None) -> pd.DataFrame:
    out = df.copy()
    if sel_ai:
        out = out[out["Nome AI"].isin(sel_ai)]
    if sel_classes:
        out = out[out["Classe"].isin(sel_classes)]
    if sel_n1:
        out = out[out["Nível 1"].isin(sel_n1)]
    if sel_linhas is not None and sel_linhas and "Linha Receita" in out.columns:
        out = out[out["Linha Receita"].isin(sel_linhas)]
    return out


def show_plotly(fig, key: str):
    st.plotly_chart(fig, use_container_width=True, key=key)


# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Leitura de Receita por Cliente", layout="wide")
st.title("Leitura de Receita por Cliente (Oficial x Acompanhamento)")

with st.sidebar:
    st.header("1) Upload dos arquivos (pode ser 1 ou 2)")
    oficial_file = st.file_uploader("Arquivo OFICIAL (.xlsx) — opcional", type=["xlsx"], key="oficial")
    acomp_file = st.file_uploader("Arquivo ACOMPANHAMENTO (.xlsx) — opcional", type=["xlsx"], key="acomp")

    st.divider()
    st.header("2) Clientes")

    clientes_file = st.file_uploader(
        "Opcional: envie um .txt/.csv com 1 código por linha",
        type=["txt", "csv"],
        key="clientes_file"
    )

    clientes_txt = st.text_area(
        "Cole os códigos dos clientes (um por linha ou separados por vírgula/;)",
        height=320,
        max_chars=200000,
        placeholder="Ex:\n2061290\n122332\n...",
        key="clientes_txt"
    )

    raw_text = clientes_txt or ""
    if clientes_file is not None:
        try:
            raw_text_file = clientes_file.getvalue().decode("utf-8", errors="ignore")
        except Exception:
            raw_text_file = str(clientes_file.getvalue())
        raw_text = (raw_text + "\n" + raw_text_file).strip()

    clientes = parse_client_input(raw_text)

    st.caption(f"Códigos detectados: {len(clientes)} | Caracteres: {len(raw_text):,}".replace(",", "."))
    st.caption("Dica: a caixa aceita scroll interno. Para 300+ linhas, role dentro do campo.")

# >>> AGORA PODE RODAR COM 1 ARQUIVO
if (oficial_file is None) and (acomp_file is None):
    st.info("Envie pelo menos 1 arquivo (.xlsx): Oficial e/ou Acompanhamento.")
    st.stop()

# Load + transform (cada um se existir)
try:
    if oficial_file is not None:
        df_oficial_raw = load_excel(oficial_file, sheet_name=0)
        df_oficial = build_official(df_oficial_raw)
    else:
        df_oficial = empty_base_df("Oficial")

    if acomp_file is not None:
        df_acomp_raw = load_excel(acomp_file, sheet_name=0)
        df_acomp = build_acompanhamento(df_acomp_raw)
    else:
        df_acomp = empty_base_df("Acompanhamento")

except Exception as e:
    st.error("Erro ao ler/interpretar os arquivos. Detalhe abaixo:")
    st.exception(e)
    st.stop()

# Base por clientes (input do usuário), separada por fonte
if clientes:
    set_clientes = set(clientes)
    df_oficial_c = df_oficial[df_oficial["Cliente"].isin(set_clientes)].copy() if not df_oficial.empty else df_oficial.copy()
    df_acomp_c = df_acomp[df_acomp["Cliente"].isin(set_clientes)].copy() if not df_acomp.empty else df_acomp.copy()
else:
    df_oficial_c = df_oficial.copy()
    df_acomp_c = df_acomp.copy()

# Aviso: clientes não encontrados em nenhuma base carregada
if clientes:
    union_clientes = set(df_oficial["Cliente"].unique()).union(set(df_acomp["Cliente"].unique()))
    not_found = [c for c in clientes if c not in union_clientes]
    if not_found:
        st.warning(
            f"{len(not_found)} cliente(s) não encontrado(s) na(s) base(s) carregada(s): "
            + ", ".join(not_found[:40]) + ("..." if len(not_found) > 40 else "")
        )

tab1, tab2, tab3 = st.tabs(["Consolidado (Comparativo)", "Oficial", "Acompanhamento"])


# =========================================
# TAB 1: COMPARATIVO (se 2 arquivos, compara; se 1 arquivo, mostra o que tiver e zera o outro)
# =========================================
with tab1:
    st.subheader("Consolidado (Comparativo entre Oficial e Acompanhamento)")

    if (oficial_file is None) or (acomp_file is None):
        st.info("Você carregou apenas 1 arquivo. O comparativo continuará aparecendo, mas a outra base ficará zerada.")

    ai_opts = sorted(set(df_oficial_c["Nome AI"].dropna().tolist()).union(set(df_acomp_c["Nome AI"].dropna().tolist())))
    classe_opts = sorted(set(df_oficial_c["Classe"].dropna().tolist()).union(set(df_acomp_c["Classe"].dropna().tolist())))
    n1_opts = sorted(set(df_oficial_c["Nível 1"].dropna().tolist()).union(set(df_acomp_c["Nível 1"].dropna().tolist())))
    linhas_opts = sorted([x for x in df_oficial_c["Linha Receita"].dropna().unique().tolist() if str(x).strip() not in ["", "nan", "NaN"]])

    colA, colB, colC = st.columns([1.2, 1.2, 1.0])
    with colA:
        sel_ai = st.multiselect("Filtrar por Nome AI", options=ai_opts, default=[], key="t1_ai")
    with colB:
        sel_classes = st.multiselect("Filtrar por Classe (Ativo / Produto)", options=classe_opts, default=[], key="t1_cl")
    with colC:
        sel_n1 = st.multiselect("Filtrar por Nível 1 (ajustado)", options=n1_opts, default=[], key="t1_n1")

    sel_linhas = st.multiselect("Filtrar por Linha Receita (somente Oficial)", options=linhas_opts, default=[], key="t1_lr")

    df_of = apply_common_filters(df_oficial_c, sel_ai, sel_classes, sel_n1, sel_linhas=sel_linhas) if not df_oficial_c.empty else df_oficial_c.copy()
    df_ac = apply_common_filters(df_acomp_c, sel_ai, sel_classes, sel_n1, sel_linhas=None) if not df_acomp_c.empty else df_acomp_c.copy()

    total_of = float(df_of["Receita"].sum()) if not df_of.empty else 0.0
    total_ac = float(df_ac["Receita"].sum()) if not df_ac.empty else 0.0
    delta = total_of - total_ac

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Receita Total (Oficial)", brl(total_of))
    k2.metric("Receita Total (Acompanhamento)", brl(total_ac))
    k3.metric("Diferença (Oficial - Acomp)", brl(delta))
    k4.metric("Clientes (união filtrada)", f"{len(set(df_of['Cliente']).union(set(df_ac['Cliente']))):,}".replace(",", "."))

    st.divider()

    st.markdown("#### Comparativo por Cliente (Oficial vs Acompanhamento)")
    df_comp = pd.concat([df_of, df_ac], ignore_index=True)

    pivot = (
        df_comp.groupby(["Cliente", "Fonte"], as_index=False)["Receita"].sum()
        .pivot(index="Cliente", columns="Fonte", values="Receita")
        .fillna(0.0)
        .reset_index()
    )
    if "Oficial" not in pivot.columns:
        pivot["Oficial"] = 0.0
    if "Acompanhamento" not in pivot.columns:
        pivot["Acompanhamento"] = 0.0

    pivot["Total"] = pivot["Oficial"] + pivot["Acompanhamento"]
    pivot["Dif (Oficial - Acomp)"] = pivot["Oficial"] - pivot["Acompanhamento"]
    pivot = pivot.sort_values("Total", ascending=False)

    st.dataframe(
        pivot.style.format({
            "Oficial": brl,
            "Acompanhamento": brl,
            "Total": brl,
            "Dif (Oficial - Acomp)": brl
        }),
        use_container_width=True,
        height=420
    )

    st.download_button(
        "Baixar comparativo (Excel)",
        data=to_excel_bytes(pivot, "Comparativo"),
        file_name="comparativo_clientes.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
        key="dl_comp"
    )

    st.divider()

    st.markdown("#### Distribuição de Receita (comparativo)")

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        st.markdown("**% por Classe — Oficial**")
        grp = df_of.groupby("Classe", as_index=False)["Receita"].sum() if not df_of.empty else pd.DataFrame(columns=["Classe", "Receita"])
        grp = grp[grp["Receita"] > 0].sort_values("Receita", ascending=False)
        if grp.empty:
            st.info("Sem dados (Oficial) após filtros.")
        else:
            fig = px.pie(grp, names="Classe", values="Receita", hole=0.35)
            fig.update_traces(textinfo="percent+label")
            show_plotly(fig, "t1_classe_oficial")

    with r1c2:
        st.markdown("**% por Classe — Acompanhamento**")
        grp = df_ac.groupby("Classe", as_index=False)["Receita"].sum() if not df_ac.empty else pd.DataFrame(columns=["Classe", "Receita"])
        grp = grp[grp["Receita"] > 0].sort_values("Receita", ascending=False)
        if grp.empty:
            st.info("Sem dados (Acompanhamento) após filtros.")
        else:
            fig = px.pie(grp, names="Classe", values="Receita", hole=0.35)
            fig.update_traces(textinfo="percent+label")
            show_plotly(fig, "t1_classe_acomp")

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        st.markdown("**% por Nível 1 — Oficial (ajustado p/ Fee Fixo)**")
        grp = df_of.groupby("Nível 1", as_index=False)["Receita"].sum() if not df_of.empty else pd.DataFrame(columns=["Nível 1", "Receita"])
        grp = grp[grp["Receita"] > 0].sort_values("Receita", ascending=False)
        if grp.empty:
            st.info("Sem dados (Oficial) após filtros.")
        else:
            fig = px.pie(grp, names="Nível 1", values="Receita", hole=0.35)
            fig.update_traces(textinfo="percent+label")
            show_plotly(fig, "t1_n1_oficial")

    with r2c2:
        st.markdown("**% por Nível 1 — Acompanhamento (ajustado p/ Fee Fixo)**")
        grp = df_ac.groupby("Nível 1", as_index=False)["Receita"].sum() if not df_ac.empty else pd.DataFrame(columns=["Nível 1", "Receita"])
        grp = grp[grp["Receita"] > 0].sort_values("Receita", ascending=False)
        if grp.empty:
            st.info("Sem dados (Acompanhamento) após filtros.")
        else:
            fig = px.pie(grp, names="Nível 1", values="Receita", hole=0.35)
            fig.update_traces(textinfo="percent+label")
            show_plotly(fig, "t1_n1_acomp")

    st.divider()

    st.markdown("#### Dados (Oficial filtrado)")
    st.dataframe(df_of, use_container_width=True, height=260)
    st.download_button(
        "Baixar Oficial filtrado (Excel)",
        data=to_excel_bytes(df_of, "Oficial_filtrado"),
        file_name="oficial_filtrado.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
        key="dl_t1_oficial"
    )

    st.markdown("#### Dados (Acompanhamento filtrado)")
    st.dataframe(df_ac, use_container_width=True, height=260)
    st.download_button(
        "Baixar Acompanhamento filtrado (Excel)",
        data=to_excel_bytes(df_ac, "Acompanhamento_filtrado"),
        file_name="acompanhamento_filtrado.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
        key="dl_t1_acomp"
    )


# =========================================
# TAB 2: OFICIAL
# =========================================
with tab2:
    st.subheader("Oficial (com filtros e gráficos)")
    st.caption("Regra aplicada: se Produto/Categoria XP = FEE FIXO, então Nível 1 = Produto/Categoria XP.")

    if oficial_file is None:
        st.info("Nenhum arquivo OFICIAL foi carregado.")
    else:
        ai_opts = sorted([x for x in df_oficial_c["Nome AI"].dropna().unique().tolist() if str(x).strip() != ""])
        classe_opts = sorted([x for x in df_oficial_c["Classe"].dropna().unique().tolist() if str(x).strip() != ""])
        n1_opts = sorted([x for x in df_oficial_c["Nível 1"].dropna().unique().tolist() if str(x).strip() != ""])
        linhas_opts = sorted([x for x in df_oficial_c["Linha Receita"].dropna().unique().tolist() if str(x).strip() not in ["", "nan", "NaN"]])

        colA, colB, colC = st.columns([1.2, 1.2, 1.0])
        with colA:
            sel_ai = st.multiselect("Filtrar por Nome AI", options=ai_opts, default=[], key="t2_ai")
        with colB:
            sel_classes = st.multiselect("Filtrar por Classe (Produto/Categoria XP)", options=classe_opts, default=[], key="t2_cl")
        with colC:
            sel_n1 = st.multiselect("Filtrar por Nível 1 (ajustado)", options=n1_opts, default=[], key="t2_n1")

        sel_linhas = st.multiselect("Filtrar por Linha Receita", options=linhas_opts, default=[], key="t2_lr")

        df = apply_common_filters(df_oficial_c, sel_ai, sel_classes, sel_n1, sel_linhas=sel_linhas)

        total = float(df["Receita"].sum())
        st.metric("Receita total (Oficial)", brl(total))

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### % da Receita por Classe (Produto/Categoria XP)")
            grp = df.groupby("Classe", as_index=False)["Receita"].sum()
            grp = grp[grp["Receita"] > 0].sort_values("Receita", ascending=False)
            if grp.empty:
                st.info("Sem dados para gerar o gráfico.")
            else:
                fig = px.pie(grp, names="Classe", values="Receita", hole=0.35)
                fig.update_traces(textinfo="percent+label")
                show_plotly(fig, "t2_classe_oficial")

        with c2:
            st.markdown("#### % da Receita por Nível 1 (ajustado p/ Fee Fixo)")
            grp = df.groupby("Nível 1", as_index=False)["Receita"].sum()
            grp = grp[grp["Receita"] > 0].sort_values("Receita", ascending=False)
            if grp.empty:
                st.info("Sem dados para gerar o gráfico.")
            else:
                fig = px.pie(grp, names="Nível 1", values="Receita", hole=0.35)
                fig.update_traces(textinfo="percent+label")
                show_plotly(fig, "t2_n1_oficial")

        st.divider()
        st.markdown("#### Dados (Oficial filtrado)")
        st.dataframe(df, use_container_width=True, height=520)

        st.download_button(
            "Baixar Oficial filtrado (Excel)",
            data=to_excel_bytes(df, "Oficial_filtrado"),
            file_name="oficial_filtrado.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            key="dl_t2_oficial"
        )


# =========================================
# TAB 3: ACOMPANHAMENTO
# =========================================
with tab3:
    st.subheader("Acompanhamento (com filtros e gráficos)")
    st.caption("Regra aplicada: se Classe do Ativo = FEE FIXO, então Nível 1 = Classe do Ativo.")

    if acomp_file is None:
        st.info("Nenhum arquivo ACOMPANHAMENTO foi carregado.")
    else:
        ai_opts = sorted([x for x in df_acomp_c["Nome AI"].dropna().unique().tolist() if str(x).strip() != ""])
        classe_opts = sorted([x for x in df_acomp_c["Classe"].dropna().unique().tolist() if str(x).strip() != ""])
        n1_opts = sorted([x for x in df_acomp_c["Nível 1"].dropna().unique().tolist() if str(x).strip() != ""])

        colA, colB, colC = st.columns([1.2, 1.2, 1.0])
        with colA:
            sel_ai = st.multiselect("Filtrar por Nome AI", options=ai_opts, default=[], key="t3_ai")
        with colB:
            sel_classes = st.multiselect("Filtrar por Classe do Ativo", options=classe_opts, default=[], key="t3_cl")
        with colC:
            sel_n1 = st.multiselect("Filtrar por Nível 1 (ajustado)", options=n1_opts, default=[], key="t3_n1")

        df = apply_common_filters(df_acomp_c, sel_ai, sel_classes, sel_n1, sel_linhas=None)

        total = float(df["Receita"].sum())
        st.metric("Receita total (Acompanhamento)", brl(total))

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### % da Receita por Classe (Classe do Ativo)")
            grp = df.groupby("Classe", as_index=False)["Receita"].sum()
            grp = grp[grp["Receita"] > 0].sort_values("Receita", ascending=False)
            if grp.empty:
                st.info("Sem dados para gerar o gráfico.")
            else:
                fig = px.pie(grp, names="Classe", values="Receita", hole=0.35)
                fig.update_traces(textinfo="percent+label")
                show_plotly(fig, "t3_classe_acomp")

        with c2:
            st.markdown("#### % da Receita por Nível 1 (ajustado p/ Fee Fixo)")
            grp = df.groupby("Nível 1", as_index=False)["Receita"].sum()
            grp = grp[grp["Receita"] > 0].sort_values("Receita", ascending=False)
            if grp.empty:
                st.info("Sem dados para gerar o gráfico.")
            else:
                fig = px.pie(grp, names="Nível 1", values="Receita", hole=0.35)
                fig.update_traces(textinfo="percent+label")
                show_plotly(fig, "t3_n1_acomp")

        st.divider()
        st.markdown("#### Dados (Acompanhamento filtrado)")
        st.dataframe(df, use_container_width=True, height=520)

        st.download_button(
            "Baixar Acompanhamento filtrado (Excel)",
            data=to_excel_bytes(df, "Acompanhamento_filtrado"),
            file_name="acompanhamento_filtrado.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            key="dl_t3_acomp"
        )
