"""
i18n_content.py -- Bilingual (English + Persian RTL) UI strings, view guides,
and parameter explanations for SAR Navigation Studio Pro (Qt6).
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# UI Chrome Strings
# ---------------------------------------------------------------------------
UI = {
    "en": {
        "app_title": "SAR Navigation Studio Pro",
        "vehicle_usv": "Boat (USV 3-DOF)",
        "vehicle_uav": "Drone (UAV 6-DOF)",
        "play": "Play",
        "pause": "Pause",
        "restart": "Restart",
        "new_noise": "New Noise",
        "speed": "Speed",
        "gnss_on": "GNSS ON",
        "gnss_off": "GNSS OUTAGE",
        "start_outage": "Start Outage",
        "outage_sec": "s",
        "mode_ekf": "Mode: EKF ⇄ ESKF",
        "mode_eskf": "ESKF Active ⇄ EKF",
        "perf_balanced": "Balanced (12 FPS)",
        "perf_smooth": "Smooth (20 FPS)",
        "perf_fast": "Fast Sim (5 FPS)",
        "theme_dark": "Dark",
        "theme_light": "Light",
        "lang_toggle": "فا",
        "inspector_btn": "Parameters",
        "guide_toggle_hide": "Hide Guide",
        "guide_toggle_show": "Show Guide",
        "guide_header": "What am I looking at?",
        "guide_try": "Try this:",
        "kpi_normal": "Normal INS",
        "kpi_model": "Model-Based",
        "kpi_flow": "Model + Flow",
        "kpi_coop": "Cooperative",
        "kpi_time": "Sim Time",
        "kpi_err_unit": "m err",
        "scenario_title": "Scenario & Flight Control",
        "pilot_steers": "Pilot steers with:",
        "chk_current": "Sea Current / Wind ON",
        "chk_gnss": "GNSS ON",
        "chk_ideal": "Ideal sensors (zero noise)",
        "chk_partner": "Partner loses GNSS too",
        "wind_model": "Wind model (drone):",
        "params_title": "Live Parameters",
        "search_placeholder": "Filter parameters...",
        "btn_page_def": "Reset Tab",
        "btn_all_def": "Reset All",
        "btn_save": "Save JSON",
        "btn_load": "Load JSON",
        "param_guide_title": "Parameter Guide",
        "param_guide_default": "Hover over or click any parameter above to read its physical meaning and effect on the filters.",
        "cat_Vehicle": "Vehicle",
        "cat_Environment": "Environment",
        "cat_Pilot": "Pilot",
        "cat_Sensors": "Sensors",
        "cat_Filter": "Filter",
        "cat_Coop": "Coop",
        "nav_grp_phys": "PHYSICS & SENSORS",
        "nav_grp_ind": "INDIVIDUAL FILTERS",
        "nav_grp_cmp": "COMPARE & COOPERATIVE",
        "nav_grp_lab": "BENCHMARK LAB",
        "exp_title": "GNSS Outage Monte-Carlo Benchmark",
        "exp_sub": "Runs all 4 filters simultaneously using the current vehicle, scenario, and parameters across multiple outage durations and random seeds.",
        "exp_dur": "Outage durations [s]:",
        "exp_seeds": "Seeds / duration:",
        "exp_start": "Outage start [s]:",
        "exp_after": "Fly after return [s]:",
        "exp_run": "Run Benchmark",
        "exp_stop": "Stop",
        "exp_csv": "Export CSV",
        "exp_ready": "Ready — configure durations and click Run Benchmark.",
        "exp_running": "Running {done}/{total} simulations...",
        "exp_done": "Completed {total} runs. Mean results shown below.",
        "exp_stopped": "Benchmark stopped by user.",
        "exp_col_note": "Mean across seeds | RMSE on = before outage, RMSE off = during outage, peak = worst error, recovery = time to return below 2x pre-outage error.",
        "toolbar_view": "View:",
        "toolbar_map": "Map:",
        "toolbar_sensor": "Sensor:",
        "toolbar_channel": "Channel:",
        "toolbar_chart3": "Third chart:",
        "toolbar_zoom_in": "Zoom +",
        "toolbar_zoom_out": "Zoom −",
        "toolbar_reset": "Reset 3D",
        "toolbar_hint_3d": "Drag to rotate  •  Scroll to zoom",
    },
    "fa": {
        "app_title": "استودیوی ناوبری جستجو و نجات دریایی (نسخه حرفه‌ای)",
        "vehicle_usv": "\u202bقایق سطحی (USV)\u202c",
        "vehicle_uav": "\u202bپهپاد (UAV 6-DOF)\u202c",
        "play": "ادامه",
        "pause": "توقف",
        "restart": "شروع مجدد",
        "new_noise": "نویز جدید",
        "speed": "سرعت",
        "gnss_on": "\u200fGNSS وصل",
        "gnss_off": "\u200fقطعی GNSS",
        "start_outage": "شروع قطعی",
        "outage_sec": "ثانیه",
        "mode_ekf": "\u202bحالت EKF ⇄ ESKF\u202c",
        "mode_eskf": "\u202bESKF فعال ⇄ EKF\u202c",
        "perf_balanced": "متعادل (۱۲ فریم)",
        "perf_smooth": "روان (۲۰ فریم)",
        "perf_fast": "شبیه‌سازی سریع (۵ فریم)",
        "theme_dark": "تیره",
        "theme_light": "روشن",
        "lang_toggle": "EN",
        "inspector_btn": "پارامترها",
        "guide_toggle_hide": "بستن راهنما",
        "guide_toggle_show": "نمایش راهنما",
        "guide_header": "در این بخش دقیقاً چه می‌بینیم؟",
        "guide_try": "پیشنهاد آزمایش:",
        "kpi_normal": "فیلتر معمولی (INS)",
        "kpi_model": "فیلتر مدل‌محور",
        "kpi_flow": "مدل + جریان/باد",
        "kpi_coop": "فیلتر تعاونی (Coop)",
        "kpi_time": "زمان شبیه‌سازی",
        "kpi_err_unit": "متر خطا",
        "scenario_title": "سناریو و هدایت خلبان",
        "pilot_steers": "خلبان با خروجی کدام فیلتر هدایت شود:",
        "chk_current": "جریان دریا / باد فعال باشد",
        "chk_gnss": "\u202bسیگنال GNSS وصل باشد\u202c",
        "chk_ideal": "سنسورهای ایده‌آل (بدون نویز)",
        "chk_partner": "\u202bهمکار هم دچار قطعی GNSS شود\u202c",
        "wind_model": "مدل باد (پهپاد):",
        "params_title": "پارامترهای زنده شبیه‌سازی",
        "search_placeholder": "جستجو در پارامترها...",
        "btn_page_def": "پیش‌فرض این تب",
        "btn_all_def": "بازنشانی همه",
        "btn_save": "\u202bذخیره JSON\u202c",
        "btn_load": "\u202bبارگذاری JSON\u202c",
        "param_guide_title": "راهنمای پارامتر انتخاب‌شده",
        "param_guide_default": "ماوس را روی هر پارامتر ببرید یا روی آن کلیک کنید تا مفهوم فیزیکی و اثرش روی فیلترها را ببینید.",
        "cat_Vehicle": "وسیله",
        "cat_Environment": "محیط",
        "cat_Pilot": "خلبان",
        "cat_Sensors": "سنسورها",
        "cat_Filter": "فیلتر",
        "cat_Coop": "تعاونی",
        "nav_grp_phys": "فیزیک و سنسورها",
        "nav_grp_ind": "فیلترهای انفرادی",
        "nav_grp_cmp": "مقایسه و ناوبری تعاونی",
        "nav_grp_lab": "آزمایشگاه مونت‌کارلو",
        "exp_title": "آزمون مونت‌کارلو قطعی GNSS",
        "exp_sub": "هر ۴ فیلتر را هم‌زمان با وسیله، سناریو و پارامترهای فعلی روی چند مدت‌زمان قطعی و سید تصادفی اجرا و مقایسه می‌کند.",
        "exp_dur": "مدت قطعی‌ها [ثانیه]:",
        "exp_seeds": "تعداد سید هر مدت:",
        "exp_start": "شروع قطعی در [ثانیه]:",
        "exp_after": "پرواز پس از وصل [ثانیه]:",
        "exp_run": "اجرای آزمون",
        "exp_stop": "توقف",
        "exp_csv": "خروجی CSV",
        "exp_ready": "آماده — مدت‌های قطعی را تنظیم کرده و «اجرای آزمون» را بزنید.",
        "exp_running": "در حال اجرای {done} از {total} شبیه‌سازی...",
        "exp_done": "تمام {total} اجرا کامل شد. میانگین خطاها در جدول پایین آمده است.",
        "exp_stopped": "آزمون توسط کاربر متوقف شد.",
        "exp_col_note": "میانگین روی سیدها | RMSE on = خطا پیش از قطعی، RMSE off = خطا حین قطعی، peak = بیشینه خطا، recovery = زمان بازگشت خطا پس از وصل GNSS.",
        "toolbar_view": "نما:",
        "toolbar_map": "نقشه:",
        "toolbar_sensor": "سنسور:",
        "toolbar_channel": "کانال:",
        "toolbar_chart3": "نمودار سوم:",
        "toolbar_zoom_in": "بزرگ‌نمایی +",
        "toolbar_zoom_out": "کوچک‌نمایی −",
        "toolbar_reset": "بازنشانی سه‌بعدی",
        "toolbar_hint_3d": "کشیدن با ماوس = چرخش  •  اسکرول = زوم",
    },
}

# ---------------------------------------------------------------------------
# Navigation Rail Metadata (13 views, grouped logically, full names)
# ---------------------------------------------------------------------------
VIEW_META = [
    {
        "id": "dynamics",
        "group": "nav_grp_phys",
        "dot": "#38BDF8",
        "en": "Dynamics 3D",
        "fa": "دینامیک سه‌بعدی",
        "guide_en": (
            "Shows the TRUE physical motion of the active vehicle (3-DOF Fossen USV or 6-DOF Ko Quadrotor), "
            "the sea current or wind field arrows, and real-time velocity, heading, and thrust/control signals."
        ),
        "try_en": "Toggle 'Sea Current / Wind ON' in the right panel or increase current/wind speed to see the vehicle crab against the flow.",
        "guide_fa": (
            "حرکت واقعی و فیزیکی وسیله فعال (قایق ۳ درجه آزادی Fossen یا پهپاد ۶ درجه آزادی Ko)، بردارهای جریان دریا یا باد، "
            "و نمودارهای زنده سرعت، زاویه سمت و نیروی رانش موتورها را نشان می‌دهد."
        ),
        "try_fa": "تیک «جریان دریا / باد» را در پنل راست خاموش و روشن کنید یا سرعت باد/جریان را بالا ببرید تا واکنش واقعی وسیله را ببینید.",
    },
    {
        "id": "sensors",
        "group": "nav_grp_phys",
        "dot": "#F59E0B",
        "en": "Sensors && Allan Dev",
        "fa": "سنسورها و واریانس آلن",
        "guide_en": (
            "Compares the true physical signal against the noisy, biased sensor measurement (Gyro, Accel, GNSS, Magnetometer, Barometer), "
            "along with error histogram and Allan deviation (noise vs. bias instability)."
        ),
        "try_en": "Switch sensors in the top bar and increase gyro bias or GNSS noise in Parameters > Sensors to watch Allan deviation shift.",
        "guide_fa": (
            "مقدار واقعی فیزیکی را با خروجی نویزی و بایاس‌دار هر سنسور (ژیروسکوپ، شتاب‌سنج، GNSS، مگنیتومتر، فشارسنج) مقایسه می‌کند "
            "و هیستوگرام خطا و نمودار انحراف آلن (تفکیک نویز سفید از ناپایداری بایاس) را رسم می‌کند."
        ),
        "try_fa": "از نوار بالا سنسور را عوض کنید و در بخش «سنسورها» بایاس ژیروسکوپ یا نویز GNSS را تغییر دهید تا اثرش را زنده ببینید.",
    },
    {
        "id": "norm_2d",
        "group": "nav_grp_ind",
        "dot": "#3B82F6",
        "en": "Normal INS — Top View",
        "fa": "فیلتر معمولی — نمای بالا",
        "guide_en": (
            "Classic INS/GNSS Kalman filter (blue) that only integrates IMU measurements without knowing the vehicle's dynamic model. "
            "The shaded band is the filter's 2-sigma uncertainty ellipse."
        ),
        "try_en": "Click 'Start Outage' above — without GNSS, pure IMU bias integration makes the blue Normal INS estimate drift rapidly.",
        "guide_fa": (
            "فیلتر کالمن کلاسیک INS/GNSS (رنگ آبی) که فقط از داده‌های IMU انتگرال می‌گیرد و از مدل دینامیکی وسیله بی‌خبر است. "
            "ناحیه سایه‌دار، بیضی عدم‌قطعیت ۲-سیگما (2DRMS) تخمین فیلتر را نشان می‌دهد."
        ),
        "try_fa": "دکمه «شروع قطعی» را در نوار بالا بزنید؛ می‌بینید که در نبود GNSS، انتگرال‌گیری از بایاس IMU باعث دریفت سریع فیلتر آبی می‌شود.",
    },
    {
        "id": "norm_3d",
        "group": "nav_grp_ind",
        "dot": "#3B82F6",
        "en": "Normal INS — 3D",
        "fa": "فیلتر معمولی — سه‌بعدی",
        "guide_en": (
            "3D view comparing the solid true vehicle against the translucent blue 'ghost' representing where the Normal INS filter believes it is."
        ),
        "try_en": "Drag the 3D scene to orbit around the vehicle during a GNSS outage to see the ghost separate from reality.",
        "guide_fa": (
            "نمای سه‌بعدی که وسیله واقعی (توپر) را در کنار شبح نیمه‌شفاف آبی (مکان و زاویه‌ای که فیلتر معمولی تصور می‌کند) نمایش می‌دهد."
        ),
        "try_fa": "در حین قطعی GNSS، صحنه سه‌بعدی را با ماوس بچرخانید تا جدا شدن تدریجی شبح آبی از وسیله واقعی را ببینید.",
    },
    {
        "id": "model_2d",
        "group": "nav_grp_ind",
        "dot": "#10B981",
        "en": "Model-Based — Top View",
        "fa": "مدل‌محور — نمای بالا",
        "guide_en": (
            "Vehicle Dynamic Model (VDM) filter (green): uses thruster/propeller commands and hull/rotor drag physics in the prediction step. "
            "It bounds velocity error during GNSS outage, though unmodeled sea current or wind still pushes it off course."
        ),
        "try_en": "Run a 60 s GNSS outage with Current/Wind OFF vs. ON to see why knowing the dynamic model alone still suffers from unknown flow.",
        "guide_fa": (
            "فیلتر مبتنی بر مدل دینامیکی (رنگ سبز): از فرمان موتورها و فیزیک درگ بدنه/ملخ در پیش‌بینی استفاده می‌کند. "
            "در قطعی GNSS جلوی واگرایی شدید سرعت را می‌گیرد، اما جریان دریا یا بادِ ناشناخته همچنان باعث انحراف تدریجی آن می‌شود."
        ),
        "try_fa": "یک قطعی ۶۰ ثانیه‌ای را یک بار با جریان/باد خاموش و یک بار روشن امتحان کنید تا نقش جریان ناشناخته را دقیق ببینید.",
    },
    {
        "id": "model_3d",
        "group": "nav_grp_ind",
        "dot": "#10B981",
        "en": "Model-Based — 3D",
        "fa": "مدل‌محور — سه‌بعدی",
        "guide_en": (
            "3D visualization of the true vehicle vs. the green Model-Based filter ghost, showing attitude and trajectory tracking in 3D space."
        ),
        "try_en": "Switch to Drone (UAV 6-DOF) and compare how the green ghost holds pitch/roll and altitude using the Ko rotor model.",
        "guide_fa": (
            "نمای سه‌بعدی وسیله واقعی در برابر شبح سبز فیلتر مدل‌محور؛ ردیابی وضعیت (رول، پچ، یاو) و مسیر سه‌بعدی را نمایش می‌دهد."
        ),
        "try_fa": "به حالت پهپاد (UAV) بروید و ببینید شبح سبز با کمک مدل دینامیکی ملخ‌ها چطور زاویه و سرعت را حفظ می‌کند.",
    },
    {
        "id": "flow_2d",
        "group": "nav_grp_ind",
        "dot": "#A855F7",
        "en": "Model + Flow — Top View",
        "fa": "مدل + جریان/باد — نمای بالا",
        "guide_en": (
            "Augmented VDM filter (purple) that estimates the unknown sea current (USV) or wind vector (UAV) online while GNSS is available, "
            "then carries that learned flow forward during GNSS outage! Check the compass inset for true vs. estimated flow."
        ),
        "try_en": "Wait ~30 s with GNSS ON so the purple arrow in the compass locks onto the true flow, then trigger a 60 s outage.",
        "guide_fa": (
            "فیلتر مدل‌محور توسعه‌یافته (رنگ بنفش) که حین وصل بودن GNSS، بردار جریان دریا (برای قایق) یا باد (برای پهپاد) را یاد می‌گیرد "
            "و در زمان قطعی GNSS از همان تخمین برای حذف دریفت استفاده می‌کند. قطب‌نمای گوشه نقشه، جریان واقعی و تخمینی را مقایسه می‌کند."
        ),
        "try_fa": "حدود ۳۰ ثانیه صبر کنید تا پیکان بنفش در قطب‌نما روی جریان واقعی قفل شود، سپس «شروع قطعی» را بزنید و دقتش را ببینید.",
    },
    {
        "id": "flow_3d",
        "group": "nav_grp_ind",
        "dot": "#A855F7",
        "en": "Model + Flow — 3D",
        "fa": "مدل + جریان/باد — سه‌بعدی",
        "guide_en": (
            "3D view of the true vehicle vs. the purple Model+Flow ghost, demonstrating how learned current/wind keeps the ghost aligned."
        ),
        "try_en": "Change current/wind direction mid-outage in Parameters > Environment to test what happens when flow changes while blind.",
        "guide_fa": (
            "نمای سه‌بعدی وسیله واقعی در برابر شبح بنفش؛ نشان می‌دهد که یادگیری جریان/باد چطور شبح را در زمان قطعی نزدیک وسیله واقعی نگه می‌دارد."
        ),
        "try_fa": "وسط قطعی GNSS، جهت یا سرعت جریان/باد را در بخش «محیط» عوض کنید تا رفتار فیلتر در برابر تغییر ناگهانی محیط را ببینید.",
    },
    {
        "id": "cmp_2d",
        "group": "nav_grp_cmp",
        "dot": "#EC4899",
        "en": "Compare All — Top View",
        "fa": "مقایسه همه — نمای بالا",
        "guide_en": (
            "Side-by-side live comparison of ALL four filters running on the exact same sensor stream: "
            "Blue = Normal INS, Green = Model-Based, Purple = Model+Flow, Teal = Cooperative (with partner range)."
        ),
        "try_en": "Switch between EKF and ESKF in the top bar and trigger a 60 s GNSS outage to see all 4 error curves diverge at once.",
        "guide_fa": (
            "مقایسه هم‌زمان و زنده هر ۴ فیلتر روی دقیقاً یک جریان داده سنسوری یکسان: "
            "آبی = معمولی، سبز = مدل‌محور، بنفش = مدل+جریان، فیروزه‌ای = تعاونی (با فاصله نسبی همکار)."
        ),
        "try_fa": "از نوار بالا بین EKF و ESKF جابه‌جا شوید و یک قطعی ۶۰ ثانیه‌ای بزنید تا تفاوت هر ۴ فیلتر را در یک قاب ببینید.",
    },
    {
        "id": "cmp_3d",
        "group": "nav_grp_cmp",
        "dot": "#EC4899",
        "en": "Compare All — 3D",
        "fa": "مقایسه همه — سه‌بعدی",
        "guide_en": (
            "3D arena displaying the true vehicle together with all filter ghosts simultaneously so you can inspect 3D drift and attitude errors."
        ),
        "try_en": "Use the 3D view controls to zoom in on the vehicle cluster during an outage.",
        "guide_fa": (
            "نمای سه‌بعدی که وسیله واقعی و شبح تمام فیلترها را هم‌زمان کنار هم نمایش می‌دهد تا اختلاف مکان و زاویه آن‌ها را مستقیم ببینید."
        ),
        "try_fa": "هنگام قطعی GNSS روی خوشه وسیله‌ها زوم کنید و زاویه دید را بچرخانید تا فاصله هر شبح از واقعیت مشخص شود.",
    },
    {
        "id": "coop_2d",
        "group": "nav_grp_cmp",
        "dot": "#14B8A6",
        "en": "Cooperative — Top View",
        "fa": "فیلتر تعاونی — نمای بالا",
        "guide_en": (
            "Cooperative UAV + USV navigation (teal): the two vehicles exchange compact state packets and acoustic/radio range measurements "
            "(orange line) using a Schmidt-Kalman consider update to prevent rumor propagation / double-counting."
        ),
        "try_en": "Run an outage with 'Partner loses GNSS too' OFF (cooperative aiding shines!) vs. ON, or toggle 'radio link ON' in Coop tab.",
        "guide_fa": (
            "ناوبری تعاونی قایق و پهپاد (رنگ فیروزه‌ای): دو عامل بسته‌های وضعیت و اندازه‌گیری فاصله رادیویی (خط نارنجی) را با هم مبادله می‌کنند "
            "و با آپدیت Schmidt-Kalman از مشکل شمارش مضاعف (Double-Counting) جلوگیری می‌کنند."
        ),
        "try_fa": "یک بار با تیک «همکار هم دچار قطعی شود» خاموش (اوج برتری تعاونی!) و یک بار روشن تست کنید، یا لینک رادیویی را در تب تعاونی قطع نمایید.",
    },
    {
        "id": "coop_3d",
        "group": "nav_grp_cmp",
        "dot": "#14B8A6",
        "en": "Cooperative — 3D",
        "fa": "فیلتر تعاونی — سه‌بعدی",
        "guide_en": (
            "3D cooperative arena showing BOTH the surface boat (USV) and flying drone (UAV), their partner copies ('x'), and the live 3D radio range link."
        ),
        "try_en": "Switch the View selector between 'both', 'boat', and 'drone' to inspect the cooperative range geometry in 3D.",
        "guide_fa": (
            "صحنه سه‌بعدی تعاونی که هم‌زمان قایق سطحی و پهپاد پرنده، کپی تخمینی هر کدام از همکارش و خط لینک رادیویی سه‌بعدی را نمایش می‌دهد."
        ),
        "try_fa": "از منوی View بالا بین «both»، «boat» و «drone» جابه‌جا شوید تا هندسه فاصله نسبی سه‌بعدی را بررسی کنید.",
    },
    {
        "id": "experiments",
        "group": "nav_grp_lab",
        "dot": "#F97316",
        "en": "Outage Experiments",
        "fa": "\u202bآزمایش قطعی GNSS\u202c",
        "guide_en": (
            "Automated multi-core Monte-Carlo benchmark: runs Normal, Model-Based, Model+Flow, and Cooperative filters across your chosen outage "
            "durations and random noise seeds, summarizes RMSE & peak errors, and exports publication-ready CSV."
        ),
        "try_en": "Set durations to '0, 15, 30, 60', choose 2-5 seeds, and click 'Run Benchmark' to generate a complete statistical comparison.",
        "guide_fa": (
            "آزمون خودکار و چندنخی مونت‌کارلو: هر ۴ فیلتر را روی مدت‌های قطعی و سیدهای تصادفی دلخواه شما اجرا می‌کند، "
            "جدول آماری RMSE، بیشینه خطا و زمان بازیابی را می‌سازد و خروجی CSV آماده پایان‌نامه می‌دهد."
        ),
        "try_fa": "مدت‌ها را روی «0, 15, 30, 60» و سید را ۲ یا ۳ بگذارید و «اجرای آزمون» را بزنید تا مقایسه آماری کامل ساخته شود.",
    },
]

# ---------------------------------------------------------------------------
# Persian Parameter Explanations (keyed by (group, param_key))
# ---------------------------------------------------------------------------
PARAM_FA: dict[tuple[str, str], tuple[str, str]] = {
    # USV
    ("usv", "m"): ("جرم بدنه قایق [kg]", "جرم کل بدنه قایق. جرم بیشتر یعنی شتاب‌گیری و توقف کندتر (اینرسی خطی بالاتر)."),
    ("usv", "Iz"): ("ممان اینرسی یاو [kg·m²]", "مقاومت بدنه در برابر چرخش حول محور عمودی. مقدار بیشتر یعنی چرخش نرم‌تر و کندتر."),
    ("usv", "Xu_dot"): ("جرم افزوده طولی [kg]", "جرم هیدرودینامیکی آبی که همراه قایق در جهت حرکت جلو جابه‌جا می‌شود."),
    ("usv", "Yv_dot"): ("جرم افزوده عرضی [kg]", "جرم هیدرودینامیکی آب در حرکت جانبی (Sway)؛ روی پایداری سرپیچ اثر دارد."),
    ("usv", "Nr_dot"): ("اینرسی افزوده دورانی [kg·m²]", "ممان اینرسی آب همراه بدنه هنگام چرخش حول محور یاو."),
    ("usv", "Xu"): ("میرایی خطی طولی [N·s/m]", "ضریب درگ هیدرودینامیکی خطی در سرعت‌های پایین در جهت حرکت جلو."),
    ("usv", "Xuu"): ("میرایی مربعی طولی [N·s²/m²]", "ضریب درگ مربعی آب در جهت جلو؛ در سرعت‌های بالاتر عامل اصلی محدودکننده سرعت است."),
    ("usv", "Yv"): ("میرایی عرضی [N·s/m]", "مقاومت آب در برابر سُر خوردن جانبی بدنه قایق."),
    ("usv", "Nr"): ("میرایی دورانی یاو [N·m·s]", "مقاومت هیدرودینامیکی آب در برابر سرعت زاویه‌ای چرخش قایق."),
    ("usv", "Tmax"): ("بیشینه رانش هر موتور [N]", "حداکثر نیروی تراست تولیدی هر یک از دو پیشران قایق."),
    ("usv", "l"): ("فاصله بازوی پیشران [m]", "فاصله عرضی هر موتور از خط مرکزی قایق؛ گشتاور چرخش با این فاصله متناسب است."),
    ("usv", "tau"): ("ثابت زمانی موتور [s]", "تأخیر دینامیکی موتور و ملخ برای رسیدن به نیروی رانش فرمان‌داده‌شده."),
    ("usv", "munk"): ("گشتاور مانک (Munk) فعال", "گشتاور هیدرودینامیکی ناپایدارکننده هنگام حرکت مایل در آب (در مدل کامل Fossen)."),
    # Quadrotor
    ("quad", "m"): ("جرم پهپاد [kg]", "جرم کل کوادکوپتر (مقاله Ko 2019 جدول ۵: ۱٫۶۰۵ کیلوگرم). جرم بیش‌ازحد باعث ناتوانی موتورها در هاور می‌شود."),
    ("quad", "Ixx"): ("ممان اینرسی رول [kg·m²]", "ممان اینرسی پهپاد حول محور X بدنه (چرخش رول)."),
    ("quad", "Iyy"): ("ممان اینرسی پچ [kg·m²]", "ممان اینرسی پهپاد حول محور Y بدنه (چرخش پچ)."),
    ("quad", "Izz"): ("ممان اینرسی یاو [kg·m²]", "ممان اینرسی پهپاد حول محور Z بدنه (چرخش یاو)."),
    ("quad", "d"): ("طول بازو [m]", "فاصله مرکز هر موتور تا مرکز جرم پهپاد."),
    ("quad", "lam1"): ("ضریب درگ ملخ λ₁ [kg/rad]", "ضریب کلیدی درگ خطی روتور در مدل Ko؛ هرچه بزرگ‌تر باشد شتاب‌سنج افقی حساسیت بیشتری به سرعت دارد."),
    ("quad", "alpha"): ("ضریب تراست ملخ α", "رابطه مربع دور موتور به نیروی تراست (f = α·r²)."),
    ("quad", "beta"): ("ضریب گشتاور ملخ β", "رابطه مربع دور موتور به گشتاور ضدچرخش یاو (τ = β·r²)."),
    # Current & Wind
    ("current", "speed"): ("سرعت جریان دریا [m/s]", "سرعت میانگین جریان آب. فیلتر معمولی و مدل‌محور از آن بی‌خبرند؛ فقط فیلتر بنفش و تعاونی آن را تخمین می‌زنند."),
    ("current", "dir"): ("جهت جریان دریا [deg]", "زاویه جهت جریان آب نسبت به شمال (درجه)."),
    ("current", "gust"): ("تلاطم جریان [m/s]", "تغییرات تصادفی سرعت جریان دریا حول مقدار میانگین."),
    ("current", "tau"): ("ثابت زمانی تلاطم جریان [s]", "سرعت تغییر تلاطم جریان آب (مدل گاوس-مارکوف)."),
    ("current", "change"): ("تغییر ناگهانی جریان", "تغییر تدریجی یا پله‌ای جریان در میانه شبیه‌سازی برای تست تطبیق‌پذیری فیلتر."),
    ("wind", "speed"): ("سرعت باد در ارتفاع ۱۰ متر [m/s]", "سرعت باد مبنا؛ فیلتر معمولی و مدل‌محور آن را نمی‌دانند و فیلتر بنفش/تعاونی آن را تخمین می‌زند."),
    ("wind", "dir"): ("جهت باد [deg]", "زاویه وزش باد (درجه)."),
    ("wind", "gust"): ("شدت تندباد [m/s]", "دامنه تندبادها و تلاطم هوا (در مدل Dryden یا Gusty)."),
    # Pilot
    ("pilot_usv", "Ud"): ("سرعت هدف قایق [m/s]", "سرعتی که خلبان خودکار روی الگوی جستجو حفظ می‌کند."),
    ("pilot_quad", "vmax"): ("بیشینه سرعت افقی پهپاد [m/s]", "حداکثر سرعت افقی پهپاد روی مسیر جستجو؛ سرعت بیشتر یعنی زاویه تیلت بیشتر."),
    ("pilot_quad", "z_cmd"): ("ارتفاع پرواز هدف [m]", "ارتفاع پروازی که کنترلر ارتفاع پهپاد حفظ می‌کند."),
    # Sensors
    ("gyro", "rate"): ("نرخ ژیروسکوپ [Hz]", "تعداد نمونه‌های ژیروسکوپ در هر ثانیه."),
    ("gyro", "noise"): ("نویز سفید ژیروسکوپ", "انحراف معیار نویز اندازه‌گیری سرعت زاویه‌ای."),
    ("gyro", "bias"): ("بایاس اولیه ژیروسکوپ", "خطای ثابت اولیه ژیروسکوپ که فیلتر باید آن را یاد بگیرد و حذف کند."),
    ("accel", "rate"): ("نرخ شتاب‌سنج [Hz]", "تعداد نمونه‌های شتاب‌سنج در هر ثانیه."),
    ("accel", "noise"): ("نویز سفید شتاب‌سنج", "انحراف معیار نویز شتاب خطی."),
    ("accel", "bias"): ("بایاس اولیه شتاب‌سنج", "خطای ثابت شتاب‌سنج؛ در نبود GNSS عامل اصلی دریفت فیلتر معمولی است."),
    ("gnss", "rate"): ("نرخ GNSS [Hz]", "تعداد موقعیت‌یابی‌های ماهواره‌ای در ثانیه."),
    ("gnss", "noise"): ("نویز موقعیت GNSS [m]", "انحراف معیار خطای افقی موقعیت GNSS."),
    ("mag", "rate"): ("نرخ مگنیتومتر [Hz]", "تعداد قرائت‌های قطب‌نما در هر ثانیه."),
    ("mag", "noise"): ("نویز مگنیتومتر [deg]", "نویز زاویه سمت (Heading) قطب‌نما."),
    ("baro", "rate"): ("نرخ فشارسنج [Hz]", "تعداد قرائت‌های ارتفاع بارومتریک پهپاد در هر ثانیه."),
    # Filter
    ("filter", "q_scale"): ("مقیاس Q (اعتماد کمتر به پیش‌بینی) [×]", "ضریب نویز فرآیند Q؛ مقدار بزرگ‌تر یعنی فیلتر کمتر به مدل/IMU و بیشتر به اندازه‌گیری‌ها اعتماد می‌کند."),
    ("filter", "r_scale"): ("مقیاس R (اعتماد کمتر به سنسور) [×]", "ضریب نویز اندازه‌گیری R؛ مقدار بزرگ‌تر یعنی خروجی نرم‌تر ولی پاسخ کندتر به تغییرات سنسور."),
    ("filter", "eskf"): ("حالت Error-State (ESKF) برای همه فیلترها", "تغییر فرمولاسیون تمام فیلترها بین EKF کلاسیک و ESKF دقیق‌تر روی منیفولد دوران (نیاز به Restart دارد)."),
    ("filter", "model_on"): ("فعال‌سازی فیلترهای مدل‌محور", "روشن/خاموش کردن اجرای فیلترهای سبز، بنفش و تعاونی."),
    # Coop / Radio
    ("radio", "link_on"): ("لینک رادیویی بین دو وسیله وصل باشد", "در صورت خاموش شدن، تبادل بسته و فاصله نسبی قطع می‌شود و فیلتر تعاونی مانند فیلتر بنفش انفرادی عمل می‌کند."),
    ("radio", "rate"): ("نرخ ارسال بسته رادیویی [Hz]", "تعداد تبادل پیام وضعیت و فاصله نسبی بین قایق و پهپاد در هر ثانیه."),
    ("radio", "range_noise"): ("نویز اندازه‌گیری فاصله [m]", "انحراف معیار خطای فاصله نسبی بین قایق و پهپاد."),
    ("radio", "loss"): ("احتمال گم‌شدن بسته رادیویی", "درصد بسته‌هایی که در کانال مخابراتی دریافت نمی‌شوند."),
}


def get_param_text(group: str, key: str, en_label: str, en_help: str, lang: str) -> tuple[str, str]:
    """Return (label, help_text) for a parameter in the requested language."""
    if lang == "fa":
        hit = PARAM_FA.get((group, key))
        if hit:
            return hit[0], hit[1]
        # Clean bilingual fallback for remaining secondary keys
        return en_label, f"{en_help}"
    return en_label, en_help
