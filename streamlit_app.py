"""
Streamlit frontend for Invoice Parser API.

Run with: streamlit run streamlit_app.py
"""


import requests
import streamlit as st
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Invoice Parser - DSPy AI",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
    <style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .stat-card {
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    .success-card {
        background: #d4edda;
        color: #155724;
    }
    .error-card {
        background: #f8d7da;
        color: #721c24;
    }
    .info-card {
        background: #d1ecf1;
        color: #0c5460;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Title
st.markdown(
    '<h1 class="main-header">📄 Invoice Parser</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align: center; color: #666; font-size: 1.2rem;'>"
    "Upload invoice images or PDFs for AI-powered data extraction using DSPy"
    "</p>",
    unsafe_allow_html=True,
)

st.divider()

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")

    api_url = st.text_input(
        "API URL",
        value="http://localhost:8000",
        help="URL of the Invoice Parser API",
    )

    extract_line_items = st.checkbox(
        "Extract Line Items",
        value=True,
        help="Extract individual products/services from the invoice",
    )

    st.divider()

    st.markdown("### 📖 Supported Formats")
    st.markdown("- **Images**: PNG, JPG, GIF, WEBP")
    st.markdown("- **Documents**: PDF (multi-page)")
    st.markdown("- **Batch**: Multiple files at once")

    st.divider()

    st.markdown("### ℹ️ About")
    st.markdown(
        "This app uses **DSPy** for robust LLM-based invoice parsing "
        "with vision-capable models like Gemini and GPT-4o-mini."
    )


def render_invoice_data(data: dict) -> None:
    """Render structured invoice data as Streamlit UI components."""
    currency = data.get("currency", "")

    if data.get("needs_review"):
        reasons = "; ".join(data.get("review_reasons") or []) or "consistency check failed"
        st.warning(f"⚠️ Needs human review: {reasons}")

    # Document type badge
    if data.get("document_type"):
        doc_type_emoji = {
            "invoice": "🧾",
            "order_confirmation": "📋",
            "delivery_note": "🚚",
            "credit_note": "💳",
        }.get(data["document_type"], "📄")
        st.markdown(
            f"**{doc_type_emoji} Document Type:** "
            f"{data['document_type'].replace('_', ' ').title()}"
        )

    # Core details
    st.markdown("##### 📝 Core Information")
    detail_col1, detail_col2, detail_col3 = st.columns(3)

    with detail_col1:
        st.metric("Invoice Number", data["invoice_number"])
        if data.get("reference_number"):
            st.metric("Reference", data["reference_number"])
        if data.get("po_number"):
            st.metric("PO Number", data["po_number"])

    with detail_col2:
        st.metric("Date", data["date"])
        if data.get("service_date"):
            st.metric("Service Date", data["service_date"])
        if data.get("due_date"):
            st.metric("Due Date", data["due_date"])
        if data.get("delivery_date"):
            st.metric("Delivery Date", data["delivery_date"])

    with detail_col3:
        st.metric("Total Amount", f"{data['total_amount']} {currency}")
        if data.get("subtotal") is not None:
            st.metric("Subtotal", f"{data['subtotal']} {currency}")
        if data.get("tax_amount") is not None:
            tax_label = (
                f"Tax ({data['tax_rate']}%)" if data.get("tax_rate") else "Tax"
            )
            st.metric(tax_label, f"{data['tax_amount']} {currency}")

    # Party information
    st.markdown("##### 👥 Parties")
    party_col1, party_col2 = st.columns(2)

    with party_col1:
        st.markdown("**Vendor:**")
        st.write(data["vendor_name"])
        if data.get("vendor_address"):
            st.caption(data["vendor_address"])
        if data.get("vendor_tax_id"):
            st.caption(f"Tax ID: {data['vendor_tax_id']}")
        if data.get("supplier_number"):
            st.caption(f"Supplier #: {data['supplier_number']}")

    with party_col2:
        if data.get("customer_name"):
            st.markdown("**Customer:**")
            st.write(data["customer_name"])
            if data.get("customer_address"):
                st.caption(data["customer_address"])
        else:
            st.caption("_Customer information not extracted_")

    # Additional details
    if data.get("payment_terms") or data.get("delivery_location") or data.get("contact_person"):
        st.markdown("##### ℹ️ Additional Details")
        if data.get("payment_terms"):
            st.write(f"**Payment Terms:** {data['payment_terms']}")
        if data.get("delivery_location"):
            st.write(f"**Delivery Location:** {data['delivery_location']}")
        if data.get("contact_person"):
            st.write(f"**Contact:** {data['contact_person']}")

    # Line items
    if data.get("line_items"):
        st.markdown("##### 📋 Line Items")

        import pandas as pd

        df = pd.DataFrame(data["line_items"])
        column_order = []
        if "item_code" in df.columns:
            column_order.append("item_code")
        column_order.extend(["description", "quantity"])
        if "unit" in df.columns:
            column_order.append("unit")
        column_order.extend(["unit_price", "total"])
        column_order = [col for col in column_order if col in df.columns]
        df = df[column_order]

        st.dataframe(df, use_container_width=True, hide_index=True)

        total = sum(item["total"] for item in data["line_items"])
        st.info(f"**Line Items Total:** {total:.2f} {currency}")

    # Raw JSON
    with st.expander("🔍 View Raw JSON"):
        st.json(data)


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_single, tab_batch = st.tabs(["📄 Single Invoice", "📦 Batch"])


# ── Single Invoice tab ────────────────────────────────────────────────────────
with tab_single:
    col1, col2 = st.columns([2, 3])

    with col1:
        st.subheader("📤 Upload Invoice")

        uploaded_file = st.file_uploader(
            "Choose an invoice file",
            type=["png", "jpg", "jpeg", "pdf", "gif", "webp"],
            accept_multiple_files=False,
            key="single_uploader",
            help="Upload a single invoice file (image or PDF)",
        )

        if uploaded_file:
            st.success(f"✅ {uploaded_file.name} selected")

            if uploaded_file.type.startswith("image/"):
                try:
                    image = Image.open(uploaded_file)
                    st.image(image, use_container_width=True)
                    uploaded_file.seek(0)
                except Exception as e:
                    st.error(f"Failed to preview image: {e}")
            else:
                st.info("📕 PDF file — preview not available")

            if st.button("🚀 Parse Invoice", type="primary", use_container_width=True, key="single_parse"):
                with st.spinner("Parsing invoice..."):
                    try:
                        uploaded_file.seek(0)
                        response = requests.post(
                            f"{api_url}/parse",
                            files={"file": (uploaded_file.name, uploaded_file, uploaded_file.type)},
                            data={"extract_line_items": str(extract_line_items).lower()},
                            timeout=600,
                        )

                        if response.status_code == 200:
                            st.session_state["single_result"] = response.json()
                            st.rerun()
                        else:
                            st.error(f"❌ API Error: {response.status_code} - {response.text}")

                    except requests.exceptions.ConnectionError:
                        st.error(
                            f"❌ **Connection Error**\n\n"
                            f"Could not connect to API at `{api_url}`\n\n"
                            f"Make sure the API server is running:\n"
                            f"```bash\nuvicorn src.main:app --reload\n```"
                        )
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
        else:
            st.info("👆 Upload an invoice file to get started")

    with col2:
        st.subheader("📊 Result")

        if "single_result" in st.session_state:
            result = st.session_state["single_result"]

            if result["success"] and result["data"]:
                st.success("✅ Extraction successful")
                render_invoice_data(result["data"])
            else:
                st.error(f"**Error:** {result.get('error', 'Unknown error')}")
        else:
            st.info("👈 Upload and parse an invoice to see results here")


# ── Batch tab ─────────────────────────────────────────────────────────────────
with tab_batch:
    col1, col2 = st.columns([2, 3])

    with col1:
        st.subheader("📤 Upload Invoices")

        uploaded_files = st.file_uploader(
            "Choose invoice files",
            type=["png", "jpg", "jpeg", "pdf", "gif", "webp"],
            accept_multiple_files=True,
            key="batch_uploader",
            help="Upload one or more invoice files (images or PDFs)",
        )

        if uploaded_files:
            st.success(f"✅ {len(uploaded_files)} file(s) selected")

            st.markdown("#### File Preview")
            for uploaded_file in uploaded_files:
                with st.expander(f"📄 {uploaded_file.name} ({uploaded_file.size / 1024:.1f} KB)"):
                    if uploaded_file.type.startswith("image/"):
                        try:
                            image = Image.open(uploaded_file)
                            st.image(image, use_container_width=True)
                            uploaded_file.seek(0)
                        except Exception as e:
                            st.error(f"Failed to preview image: {e}")
                    else:
                        st.info("📕 PDF file — preview not available")

            if st.button("🚀 Parse Invoices", type="primary", use_container_width=True, key="batch_parse"):
                with st.spinner("Processing invoices..."):
                    try:
                        files = []
                        for uploaded_file in uploaded_files:
                            uploaded_file.seek(0)
                            files.append(
                                ("files", (uploaded_file.name, uploaded_file, uploaded_file.type))
                            )

                        response = requests.post(
                            f"{api_url}/parse-invoice",
                            files=files,
                            data={"extract_line_items": str(extract_line_items).lower()},
                            timeout=600,
                        )

                        if response.status_code == 200:
                            st.session_state["batch_results"] = response.json()
                            st.rerun()
                        else:
                            st.error(f"❌ API Error: {response.status_code} - {response.text}")

                    except requests.exceptions.ConnectionError:
                        st.error(
                            f"❌ **Connection Error**\n\n"
                            f"Could not connect to API at `{api_url}`\n\n"
                            f"Make sure the API server is running:\n"
                            f"```bash\nuvicorn src.main:app --reload\n```"
                        )
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
        else:
            st.info("👆 Upload invoice files to get started")

    with col2:
        st.subheader("📊 Results")

        if "batch_results" in st.session_state:
            results = st.session_state["batch_results"]

            # Summary stats
            st.markdown("#### Summary")
            stat_col1, stat_col2, stat_col3 = st.columns(3)

            with stat_col1:
                st.markdown(
                    f'<div class="stat-card info-card">'
                    f'<h2>{results["total_files"]}</h2>'
                    f'<p>Total Files</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with stat_col2:
                st.markdown(
                    f'<div class="stat-card success-card">'
                    f'<h2>{results["successful"]}</h2>'
                    f'<p>Successful</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with stat_col3:
                st.markdown(
                    f'<div class="stat-card error-card">'
                    f'<h2>{results["failed"]}</h2>'
                    f'<p>Failed</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            st.divider()
            st.markdown("#### Parsed Invoices")

            for result in results["results"]:
                with st.expander(
                    f"{'✅' if result['success'] else '❌'} {result['filename']}",
                    expanded=True,
                ):
                    if result["success"] and result["data"]:
                        render_invoice_data(result["data"])
                    else:
                        st.error(f"**Error:** {result.get('error', 'Unknown error')}")
        else:
            st.info("👈 Upload and parse invoices to see results here")


# Footer
st.divider()
st.markdown(
    "<p style='text-align: center; color: #999; font-size: 0.9rem;'>"
    "Powered by <strong>DSPy</strong> • Built with <strong>FastAPI</strong> & <strong>Streamlit</strong>"
    "</p>",
    unsafe_allow_html=True,
)
