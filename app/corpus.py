"""Fictional company corpus. Every document carries the roles allowed to see it.
RBAC is enforced BEFORE retrieval, never as a post-filter on answers."""
from dataclasses import dataclass

ALL = ("employee", "manager", "hr", "finance", "admin")

@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    lang: str
    roles: tuple
    body: str

DOCS = [
 Doc("vpn-setup","VPN setup","en",ALL,
  "Install the NordWerk VPN client from the software portal. Sign in with your company account and approve the push notification. If the VPN drops every few minutes, switch the protocol to WireGuard in settings and restart the client. VPN access is required for internal tools when working remotely."),
 Doc("password-reset","Password reset","en",ALL,
  "To reset a forgotten password, use the identity portal and confirm with your hardware key or authenticator app. Passwords must be at least 14 characters. If you are locked out after five failed attempts, wait 15 minutes or ask IT support to unlock the account."),
 Doc("leave-policy","Annual leave policy","en",ALL,
  "Employees get 28 days of annual leave per year. Request leave in the HR system at least two weeks ahead for absences longer than three days. Your manager approves or declines within five working days. Unused leave carries over until 31 March of the next year."),
 Doc("leave-policy-ar","سياسة الإجازة السنوية","ar",ALL,
  "يحصل الموظفون على 28 يوم إجازة سنوية في السنة. اطلب الإجازة في نظام الموارد البشرية قبل أسبوعين على الأقل إذا كانت أكثر من ثلاثة أيام. يوافق المدير أو يرفض خلال خمسة أيام عمل. تنتقل الإجازة غير المستخدمة حتى 31 مارس من السنة التالية."),
 Doc("leave-policy-fr","Politique de congés annuels","fr",ALL,
  "Les employés disposent de 28 jours de congés annuels par an. Demandez vos congés dans le système RH au moins deux semaines à l'avance pour plus de trois jours. Votre manager approuve ou refuse sous cinq jours ouvrés. Les congés non utilisés sont reportés jusqu'au 31 mars."),
 Doc("expenses","Expense claims","en",ALL,
  "Submit expense claims within 60 days with a receipt photo. Meals during business travel are reimbursed up to 40 euros per day. Claims above 500 euros need manager approval before purchase. Finance pays approved claims with the next payroll run."),
 Doc("expenses-fr","Notes de frais","fr",ALL,
  "Soumettez vos notes de frais sous 60 jours avec une photo du reçu. Les repas en déplacement professionnel sont remboursés jusqu'à 40 euros par jour. Les dépenses au-dessus de 500 euros demandent l'accord du manager avant l'achat."),
 Doc("salary-bands","Salary bands 2026","en",("hr","admin"),
  "Confidential salary bands: Band 3 ranges from 48000 to 62000 euros, Band 4 from 62000 to 80000, Band 5 from 80000 to 105000. Band placement depends on role scope and market data. HR reviews bands every January."),
 Doc("disciplinary","Disciplinary process","en",("hr","manager","admin"),
  "Managers must document performance concerns with dates and examples before starting a formal process. HR attends every formal meeting. The employee may bring a colleague. Written warnings stay on file for 12 months."),
 Doc("laptop-replacement","Laptop replacement","en",ALL,
  "Laptops are replaced every four years or sooner if the battery health falls below 70 percent. Back up your files, then book a swap slot with IT. A loaner laptop is available for up to two weeks while yours is repaired."),
 Doc("shipping-delays","Shipping delays playbook","en",("employee","manager","admin"),
  "If a shipment is delayed more than 48 hours, notify the customer with a new delivery estimate and offer free express upgrade. Check the carrier tracking first. Escalate to the operations lead when a whole route is affected."),
 Doc("warehouse-safety","Warehouse safety","en",ALL,
  "Wear safety shoes and a high-visibility vest in the warehouse at all times. Report damaged racking to the shift lead immediately. Forklift lanes are pedestrian-free zones. Report every accident, even minor ones, the same day."),
 Doc("refund-policy","Customer refunds","en",ALL,
  "Customers can return items within 30 days for a full refund to the original payment method. Refunds are processed within five working days after the item arrives. Damaged items are refunded without return shipping costs."),
 Doc("refund-policy-ar","سياسة استرداد العملاء","ar",ALL,
  "يمكن للعملاء إرجاع المنتجات خلال 30 يوما واسترداد المبلغ كاملا إلى وسيلة الدفع الأصلية. تتم معالجة الاسترداد خلال خمسة أيام عمل بعد وصول المنتج. المنتجات التالفة تسترد دون تكاليف شحن الإرجاع."),
 Doc("phishing","Phishing and IT security","en",ALL,
  "Never enter your password after clicking a link in an email. Report suspicious messages with the report-phishing button. IT will never ask for your password by phone or chat. Enable the authenticator app on every account."),
 Doc("onboarding","New joiner onboarding","en",("manager","hr","admin"),
  "Managers order hardware two weeks before the start date and assign a buddy. Week one covers accounts, security training and team introductions. Set 30-60-90 day goals in the first week and review them monthly during probation."),
 Doc("payroll-dates","Payroll dates","en",("finance","hr","admin"),
  "Payroll runs on the 25th of each month. Timesheets close on the 20th. Overtime submitted after the 20th is paid the following month. Finance sends payslips by email on payday."),
 Doc("travel-policy","Business travel","en",ALL,
  "Book trains before flights for trips under five hours. Hotels are capped at 140 euros per night in Germany. Keep boarding passes for expenses. Travel insurance covers all employees on approved business trips."),
 Doc("remote-work","Remote work rules","en",ALL,
  "Employees may work remotely up to three days per week with manager agreement. Core hours are 10:00 to 15:00 Berlin time. Remote work from outside the EU needs HR approval at least four weeks ahead for tax reasons."),
 Doc("data-retention","Data retention","en",("admin","hr"),
  "Customer data is deleted after seven years unless legal hold applies. Support tickets are anonymised after three years. Admins run the retention job monthly and log every deletion batch."),
 Doc("order-tracking","Order tracking help","en",ALL,
  "Customers track orders with the link in the shipping email. Tracking updates can lag up to six hours after a parcel scan. If tracking shows delivered but nothing arrived, wait one day then contact support."),
 Doc("sick-leave","Sick leave","en",ALL,
  "Call your manager before 9:00 if you are sick. A doctor's note is required from the third day of illness. Upload the note to the HR system. You do not need to share your diagnosis with your manager."),
 Doc("sick-leave-ar","الإجازة المرضية","ar",ALL,
  "اتصل بمديرك قبل الساعة التاسعة إذا كنت مريضا. شهادة الطبيب مطلوبة من اليوم الثالث للمرض. ارفع الشهادة في نظام الموارد البشرية. لا تحتاج إلى مشاركة تشخيصك مع مديرك."),
]
