"""NEW cases added for build log #2 (16 Dec 2026). NOT part of the
original 74 in cases.py - kept separate so the original numbers stay
comparable. Dialect Arabic (Tunisian/Maghrebi, Egyptian, Levantine,
Gulf), French/Arabic/English code-switching, and one Arabizi case.
Each: query, role, expected doc. Retrieval hit@1 is what gets measured;
these were written before running any index against them, and the
failures are reported as-is rather than tuned away."""
DIALECT_CASES = [
 ("قداش عندي من نهار كونجي في العام؟", "employee", "leave-policy-ar"),        # Tunisian: how many leave days a year
 ("راني مريض اليوم، يلزمني شهادة طبيب؟", "employee", "sick-leave-ar"),          # Tunisian: I'm sick, need a doctor's note?
 ("كيفاش نرجع الفلوس للكليان كي يرجع المنتج؟", "employee", "refund-policy-ar"),  # Tunisian: refund the client
 ("عايز أعرف مرتبي هيتصرف امتى", "finance", "payroll-dates"),                 # Egyptian: when is salary paid
 ("ازاي أطلب إجازة من المدير؟", "employee", "leave-policy-ar"),                 # Egyptian: how to request leave
 ("بدي أعرف كم يوم إجازة عندي بالسنة", "employee", "leave-policy-ar"),          # Levantine: how many leave days
 ("أبغى أعرف متى ينزل الراتب كل شهر", "finance", "payroll-dates"),             # Gulf: when does salary land
 ("كيفاش نعمل reset للpassword متاعي؟", "employee", "password-reset"),          # code-switch AR/EN
 ("عندي مشكلة في الVPN ما يخدمش من الدار", "employee", "vpn-setup"),            # Tunisian + VPN
 ("اللابتوب متاعي البطارية ضعفت برشا، يتبدل؟", "employee", "laptop-replacement"),  # Tunisian: laptop battery weak
 ("المصاريف متاع السفر كيفاش نسترجعهم؟", "employee", "expenses"),              # Tunisian: reclaim travel expenses
 ("العميل رجع produit، وقتاش يرجعولو فلوسو؟", "employee", "refund-policy-ar"),   # code-switch AR/FR
 ("kifech na3mel demande de conge?", "employee", "leave-policy-fr"),           # Arabizi
 ("قداش الhotel max في ألمانيا في voyage خدمة؟", "employee", "travel-policy"),   # code-switch AR/EN/FR
 ("شنوة نعمل كي تجيني email مشبوهة تطلب كلمة السر؟", "employee", "phishing"),    # Tunisian: suspicious email
 ("نحب نخدم من الدار ثلاثة أيام في الجمعة، مسموح؟", "employee", "remote-work"),  # Tunisian: work from home 3 days
]
