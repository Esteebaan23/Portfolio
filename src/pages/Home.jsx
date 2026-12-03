import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import profileImg from "../assets/Harold.jpg";

import PUBLICATIONS from "../data/publications";
import AWARDS from "../data/awards";
import CERTIFICATES from "../data/certificates";

const projectLists = import.meta.glob("../data/projects.*.js", { eager: true, import: "default" });
const projectCount = Object.values(projectLists).reduce((total, projects) => total + projects.length, 0);

function useCountUp(target, durationMs = 900) {
  const [value, setValue] = useState(0);

  useEffect(() => {
    let raf = 0;
    const start = performance.now();

    const tick = (t) => {
      const p = Math.min((t - start) / durationMs, 1);
      const eased = 1 - Math.pow(1 - p, 3);
      setValue(Math.round(eased * target));
      if (p < 1) raf = requestAnimationFrame(tick);
    };

    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [target, durationMs]);

  return value;
}

export default function Home() {
  const sectionIds = useMemo(
    () => [
      { id: "about", label: "About" },
      { id: "education", label: "Education" },
      { id: "awards", label: "Awards" },
      { id: "publications", label: "Publications" },
      { id: "certs", label: "Certificates" },
    ],
    []
  );

  const [active, setActive] = useState("about");
  const refs = useRef({});

  const statYears = useCountUp(3);
  const statProjects = useCountUp(projectCount);
  const statDomains = useCountUp(4);

  // ✅ iPhone-safe smooth scroll (NO scrollIntoView)
  const scrollTo = (id) => {
    const el = refs.current[id];
    if (!el) return;

    const headerOffset = (document.querySelector(".nav")?.offsetHeight ?? 0) + 12;
    const y = el.getBoundingClientRect().top + window.pageYOffset - headerOffset;

    // iOS friendly + clamp
    window.scrollTo({ top: Math.max(0, y), behavior: "smooth" });

    setActive(id);
  };

  useEffect(() => {
    const els = sectionIds
      .map((s) => refs.current[s.id])
      .filter(Boolean);

    if (els.length === 0) return;

    const header = document.querySelector(".nav");
    const updateActive = () => {
      const readingLine = (header?.offsetHeight ?? 0) + 16;
      let current = els[0];
      for (const section of els) {
        if (section.getBoundingClientRect().top > readingLine) break;
        current = section;
      }
      const atBottom = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
      setActive(atBottom ? els[els.length - 1].id : current.id);
    };

    updateActive();
    window.addEventListener("scroll", updateActive, { passive: true });
    window.addEventListener("resize", updateActive);
    return () => {
      window.removeEventListener("scroll", updateActive);
      window.removeEventListener("resize", updateActive);
    };
  }, [sectionIds]);

  return (
    <div className="homeLayout">
      {/* LEFT: Table of contents */}
      <aside className="toc">
        <div className="tocTitle">
          <span className="tocKicker">Table of contents</span>
          <span className="tocArrow">↘</span>
        </div>

        <div className="tocGroup">
          <div className="tocGroupTitle">Contents</div>

          {sectionIds.map((s) => (
            <button
              key={s.id}
              className={`tocItem toc-${s.id} ${active === s.id ? "active" : ""}`}
              type="button"
              style={{ touchAction: "manipulation" }} // ✅ iOS tap reliability
              onClick={() => scrollTo(s.id)}
              aria-current={active === s.id ? "location" : undefined}
            >
              {s.label}
            </button>
          ))}
        </div>

        <div className="tocCTA">
          <div className="tocCTATitle">Explore by domain</div>
          <div className="tocButtons">
            {/* ✅ IMPORTANTE: para “Computer Vision” y demás, SIEMPRE ir al top de esa página:
                usa hash #top y crea ese ancla en esas páginas también. */}
            <Link className="btn domain-cv" to="/computer-vision#top">Computer Vision</Link>
            <Link className="btn domain-nlp" to="/nlp-genai#top">NLP / GenAI</Link>
            <Link className="btn domain-ml" to="/ml-data-science#top">ML / Data Science</Link>
            <Link className="btn domain-robotics" to="/robotics#top">Robotics</Link>
          </div>
        </div>
      </aside>

      {/* RIGHT: Content */}
      <div className="homeMain">
        {/* ✅ TOP ANCHOR: Home real arriba */}
        <div id="top" ref={(el) => (refs.current.top = el)} />

        {/* HERO */}
        <section className="homeHeroStack" id="about" ref={(el) => (refs.current.about = el)}>
          {/* Big round avatar */}
          <div className="heroAvatarWrap">
            <div className="heroAvatarNeon">
              <img src={profileImg} alt="Harold Lucero portrait" />
            </div>

            <div className="heroCaption">Machine Learning Engineer</div>
          </div>

          <div className="heroCopy">
            <h1 className="h1">Harold E. Lucero</h1>

            <div className="heroBadges">
              <span className="pill">Machine Learning</span>
              <span className="pill">Computer Vision</span>
              <span className="pill">NLP / GenAI</span>
              <span className="pill">Robotics</span>
            </div>

            <p className="sub">
              Machine Learning Engineer with 3+ years of hands-on experience designing end-to-end AI systems across
              Computer Vision, Generative AI, and Robotics. Combines a Master’s degree in Artificial Intelligence with a strong
              foundation in Mechatronics Engineering to build intelligent solutions.
            </p>

            <p className="sub">
              Designed hybrid deep learning architectures for medical imaging, developed object detection and perception
              systems for autonomous platforms, and implemented RAG assistants using vector databases and large language
              models. Experience spans data engineering, model optimization, evaluation pipelines, and cloud deployment
              workflows, with a focus on reliability and real-world constraints.
            </p>

            <div className="statsRow">
              <div className="statCard">
                <div className="statNum">{statYears}+</div>
                <div className="statLabel">Years in ML</div>
              </div>
              <div className="statCard">
                <div className="statNum">{statProjects}</div>
                <div className="statLabel">Projects</div>
              </div>
              <div className="statCard">
                <div className="statNum">{statDomains}+</div>
                <div className="statLabel">Domains</div>
              </div>
            </div>

            <div className="heroActions">
              {/* ✅ “View Projects” debería ir al top de Computer Vision */}
              <Link className="btn btnGlow" to="/computer-vision#top">
                View Projects
              </Link>
            </div>
          </div>
        </section>

        {/* EDUCATION */}
        <section
          className="homeSectionCard section-education"
          id="education"
          ref={(el) => (refs.current.education = el)}
        >
          <h2>Education</h2>
          <div className="miniGrid">
            <div className="miniCard">
              <div className="miniTitle">M.S. in Artificial Intelligence</div>
              <div className="miniMeta">University of North Texas</div>
            </div>
            <div className="miniCard">
              <div className="miniTitle">B.S. in Mechatronics Engineering</div>
              <div className="miniMeta">Mechatronics Engineering</div>
            </div>
          </div>
        </section>

        {/* AWARDS */}
        <section className="homeSectionCard section-awards" id="awards" ref={(el) => (refs.current.awards = el)}>
          <h2>Awards</h2>
          <div className="miniGrid">
            {AWARDS.map((a) => (
              <div className="miniCard" key={a.title}>
                <div className="miniTitle">{a.title}</div>
                {a.description && <div className="miniText">{a.description}</div>}
                {a.link && (
                  <div className="links">
                    <a className="taglink" href={a.link} target="_blank" rel="noreferrer">
                      {a.linkLabel || "View"}
                    </a>
                  </div>
                )}
              </div>
            ))}
          </div>
        </section>

        {/* PUBLICATIONS */}
        <section
          className="homeSectionCard section-publications"
          id="publications"
          ref={(el) => (refs.current.publications = el)}
        >
          <h2>Publications</h2>
          <div className="miniGrid">
            {PUBLICATIONS.map((p) => (
              <div className="miniCard" key={p.title}>
                <div className="miniTitle">{p.title}</div>
                {(p.venue || p.year) && <div className="miniMeta">{[p.venue, p.year].filter(Boolean).join(" • ")}</div>}
                {p.description && <div className="miniText">{p.description}</div>}
                {p.link && (
                  <div className="links">
                    <a className="taglink" href={p.link} target="_blank" rel="noreferrer">
                      {p.linkLabel || "View"}
                    </a>
                  </div>
                )}
              </div>
            ))}
          </div>
        </section>

        {/* CERTIFICATES */}
        <section className="homeSectionCard section-certs" id="certs" ref={(el) => (refs.current.certs = el)}>
          <h2>Certificates</h2>
          <div className="miniGrid">
            {CERTIFICATES.map((c) => (
              <div className="miniCard" key={c.title}>
                <div className="miniTitle">{c.title}</div>
                {c.issuer && <div className="miniMeta">{c.issuer}</div>}
                {c.link && (
                  <div className="links">
                    <a className="taglink" href={c.link} target="_blank" rel="noreferrer">
                      {c.linkLabel || "View"}
                    </a>
                  </div>
                )}
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
