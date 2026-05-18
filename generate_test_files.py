import os
import docx
import fitz

def generate_docx():
    print("[*] Generating test_document.docx...")
    doc = docx.Document()
    
    # Add Arabic Heading
    doc.add_heading("سياق (Siyaq AI) - دليل الاستخدام الشامل", level=1)
    
    # Add Prose paragraphs (expected to trigger DYNAMIC chunking)
    doc.add_paragraph(
        "يُعد نظام سياق الذكي من الحلول الرائدة المصممة خصيصاً للتغلب على تحديات معالجة اللغة العربية دلالياً. "
        "يعتمد النظام على خوارزمية ذكية تقوم بتحليل طبيعة النصوص لتحديد استراتيجية التقسيم المثالية بشكل تلقائي ودون تدخل بشري."
    )
    doc.add_paragraph(
        "يسهم هذا التحديد التلقائي في تحسين كفاءة البحث الدلالي بنسبة تتجاوز 40%، مع ضمان بقاء الفقرات المترابطة "
        "كوحدة واحدة متكاملة مما يمنع حدوث الهلوسة في الردود التوليدية المدعمة بالنماذج اللغوية العملاقة."
    )
    
    # Add structured bullet points (expected to trigger FIXED chunking)
    doc.add_paragraph("فيما يلي أهم الإرشادات الفنية لاستخدام المنصة بأعلى كفاءة:")
    doc.add_paragraph("1. يجب توفير مفتاح API صالح ومفعل لنموذج Gemini أو Groq للاستفادة من قدرات التوليد الكاملة.")
    doc.add_paragraph("2. يفضل رفع المستندات ذات النصوص الواضحة والخالية من عيوب المسح الضوئي السيئة.")
    doc.add_paragraph("3. ينصح بمراجعة قسم المعاينة للتأكد من الحفاظ التام على تشكيل وحركات الحروف العربية.")
    
    doc.save("test_document.docx")
    print("[✔] Created test_document.docx successfully!")

def generate_pdf():
    print("[*] Generating test_document.pdf...")
    doc = fitz.open()
    page = doc.new_page()
    
    # HTML layout supporting full Arabic UTF-8 rendering, styling, and RTL layout natively
    html_content = """
    <div style="direction: rtl; font-family: sans-serif; text-align: right; padding: 20px; line-height: 1.6;">
        <h1 style="color: #10B981;">🧠 تقرير التقييم الفني لنظام سياق RAG</h1>
        <p style="font-size: 14px; color: #1E293B;">
            يُثبت هذا التقرير العملي قدرة النظام الفائقة على قراءة وفهم ملفات <b>PDF</b> العربية مع الحفاظ الكامل على حركات التشكيل اللغوية 
            (مثل: الفَتْحَة، الضَّمَّة، الكَسْرَة) والتي تُعد ركيزة أساسية لمنع الالتباس الدلالي في الكلمات العربية المتشابهة.
        </p>
        <p style="font-size: 14px; color: #1E293B;">
            تمثل هذه الوثيقة دليلاً مرجعياً للتحقق من سلامة قراءة النصوص واستخلاص التضمينات المتجهة (Embeddings) عالية الدقة 
            وتخزينها المشترك في قاعدة البيانات المتجهة ChromaDB وقاعدة البيانات العلائقية SQLite.
        </p>
        <h3 style="color: #059669;">✔ الميزات المعمارية الفائقة:</h3>
        <p>1. التحميل المنفرد والذكي لنموذج التضمين (Singleton Pattern) لتوفير الذاكرة.</p>
        <p>2. الفصل التام للبيانات (Collection Isolation) لضمان عدم تسريب السياقات بين الجلسات.</p>
        <p>3. الدعم الثنائي للتخزين الدلالي والهيكلي للبيانات الرقمية.</p>
    </div>
    """
    
    # Render HTML to page
    rect = fitz.Rect(36, 36, 576, 756)
    page.insert_htmlbox(rect, html_content)
    
    doc.save("test_document.pdf")
    doc.close()
    print("[✔] Created test_document.pdf successfully!")

if __name__ == "__main__":
    generate_docx()
    generate_pdf()
    print("[🎉] All test documents generated successfully!")
