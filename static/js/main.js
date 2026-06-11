document.addEventListener("DOMContentLoaded", () => {
    const navLinks = document.querySelectorAll(".navbar .nav-link");
    const currentPath = window.location.pathname;

    navLinks.forEach((link) => {
        const href = link.getAttribute("href");
        if (href === currentPath) {
            link.classList.add("active");
        }
    });
});
