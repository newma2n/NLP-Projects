from langchain.agents import create_pandas_dataframe_agent
from langchain.llms import HuggingFaceHub
import streamlit as st
import pandas as pd
import os
import uuid
import json
from dotenv import load_dotenv  # <- pour lire les variables d'environnement

# -------------------------------
# CONFIG
# -------------------------------
load_dotenv()  # charge les variables depuis le fichier .env

HF_TOKEN = os.getenv("HF_TOKEN")  # Token HuggingFace lu depuis .env
MODEL_REPO = "google/flan-t5-base"  # modèle public stable

# -------------------------------
# HELPER FUNCTIONS
# -------------------------------
def get_hf_llm():
    return HuggingFaceHub(
        repo_id=MODEL_REPO,
        huggingfacehub_api_token=HF_TOKEN,
        model_kwargs={"temperature": 0, "max_new_tokens": 256},
    )


def check_table_output_dict(output_dict):
    expected_keys = ['date', 'debit', 'credit', 'description']
    for key in expected_keys:
        if key not in output_dict or not output_dict[key]:
            return False
    return True


def get_table_columns(df):
    llm = get_hf_llm()

    transaction_template = """
    For the given dataframe, identify column names:
    - date: column with transaction date
    - debit: column representing debit/outflow
    - credit: column representing credit/inflow
    - description: column with transaction details
    - transaction_type: column with type of transaction if available

    Respond ONLY in valid JSON with keys:
    date, debit, credit, description, transaction_type

    data columns: {columns}
    """

    prompt = transaction_template.format(columns=list(df.columns))

    # ---- call HuggingFace API ----
    response = llm.client(inputs=prompt, params=llm.model_kwargs, raw_response=True)

    try:
        text_output = response.json()[0]['generated_text']
        output_dict = json.loads(text_output)
    except Exception:
        return False

    if not check_table_output_dict(output_dict):
        return False

    return output_dict


def get_transaction_summary(df, table_columns):
    total_credit = df[table_columns['credit']].sum()
    total_debit = df[table_columns['debit']].sum()
    date_range = f"{df[table_columns['date']].min()} to {df[table_columns['date']].max()}"
    transaction_count = len(df)

    summary = f"""
    📊 **Account Summary**
    - Date range: {date_range}
    - Total credit: ₦{total_credit:,.2f}
    - Total debit: ₦{total_debit:,.2f}
    - Number of transactions: {transaction_count}
    """
    return summary


# -------------------------------
# STREAMLIT APP
# -------------------------------
def main():
    st.set_page_config(page_title="Scolo", page_icon=":moneybag:")

    st.header("🦜🔗 AI Intelligence Analyst")
    st.markdown("Upload an Excel file to analyze transactions.")

    uploaded_file = st.file_uploader("Choose an Excel file", type='xlsx')

    if uploaded_file is not None:
        unique_filename = str(uuid.uuid4()) + '.xlsx'
        uploads_folder = 'uploads'
        os.makedirs(uploads_folder, exist_ok=True)
        file_path = os.path.join(uploads_folder, unique_filename)
        with open(file_path, 'wb') as f:
            f.write(uploaded_file.getvalue())

        df = pd.read_excel(uploaded_file)

        if st.checkbox("Show raw data"):
            st.dataframe(df)

        table_columns = get_table_columns(df)
        if not table_columns:
            st.error("❌ Unable to extract table columns. Check your data.")
            st.stop()

        st.success("✅ Columns detected!")
        st.json(table_columns)

        with st.expander("Account Summary"):
            summary = get_transaction_summary(df, table_columns)
            st.info(summary)


if __name__ == "__main__":
    main()
