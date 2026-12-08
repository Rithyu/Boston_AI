// GSAP motion with one rule: never animate a measured number (no count-up), only entrances of whole cards.
// Off under prefers-reduced-motion and in Projector mode.
import { useLayoutEffect, type RefObject } from "react";
import gsap from "gsap";

export const reducedMotion = () =>
  window.matchMedia("(prefers-reduced-motion: reduce)").matches || document.documentElement.classList.contains("projector");

/** Stagger the direct children marked [data-reveal] inside `ref` when `key` changes. */
export function useReveal(ref: RefObject<HTMLElement | null>, key: unknown) {
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el || reducedMotion()) return;
    const items = el.querySelectorAll<HTMLElement>("[data-reveal]");
    if (!items.length) return;
    const tween = gsap.fromTo(items, { autoAlpha: 0, y: 18 },
      { autoAlpha: 1, y: 0, duration: 0.42, stagger: 0.06, ease: "back.out(1.4)", clearProps: "transform,opacity,visibility" });
    return () => { tween.kill(); };
  }, [ref, key]);
}

export function slideIn(el: HTMLElement | null) {
  if (!el || reducedMotion()) return;
  gsap.fromTo(el, { x: 60, autoAlpha: 0 }, { x: 0, autoAlpha: 1, duration: 0.28, ease: "power2.out" });
}
