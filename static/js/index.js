window.HELP_IMPROVE_VIDEOJS = false;

(() => {
  const carousel = document.querySelector('.figure-carousel');
  if (!carousel) return;

  const slides = carousel.querySelectorAll('.carousel-slide');
  const dots = carousel.querySelectorAll('.carousel-dot');
  const prevBtn = carousel.querySelector('.carousel-control.prev');
  const nextBtn = carousel.querySelector('.carousel-control.next');
  const autoplayInterval = 5000;
  let currentIndex = 0;
  let timerId = null;

  const setSlide = (index) => {
    const total = slides.length;
    currentIndex = (index + total) % total;
    slides.forEach((s, i) => s.classList.toggle('active', i === currentIndex));
    dots.forEach((d, i) => d.classList.toggle('active', i === currentIndex));
  };

  const startAutoplay = () => {
    stopAutoplay();
    timerId = setInterval(() => setSlide(currentIndex + 1), autoplayInterval);
  };

  const stopAutoplay = () => {
    if (timerId !== null) {
      clearInterval(timerId);
      timerId = null;
    }
  };

  prevBtn && prevBtn.addEventListener('click', () => setSlide(currentIndex - 1));
  nextBtn && nextBtn.addEventListener('click', () => setSlide(currentIndex + 1));
  dots.forEach((dot, i) => dot.addEventListener('click', () => setSlide(i)));

  carousel.addEventListener('mouseenter', stopAutoplay);
  carousel.addEventListener('mouseleave', startAutoplay);

  setSlide(0);
  startAutoplay();
})();
